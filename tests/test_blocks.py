"""Numerical tests for the Qwen3 block engine on real pretrained weights."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from mesh.qwen3 import (BlockRunner, ShardReader, load_blocks, load_config, load_edges,
                        rms_norm)

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"


def have_model() -> bool:
    return (MODEL / "model.safetensors").exists()


@unittest.skipUnless(have_model(), "Qwen3-0.6B checkpoint not downloaded")
class BlockMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.raw = load_config(MODEL)
        cls.embed, cls.norm, cls.head = load_edges(MODEL, cls.cfg)
        from mesh.reference import Reference

        cls.reference = Reference(str(MODEL), dtype=torch.float32)
        cls.ids = [785, 2847, 11, 1879, 6621]

    def test_first_two_blocks_match_transformers(self):
        out = self.reference.model(input_ids=torch.tensor([self.ids]), output_hidden_states=True)
        states = [h[0].float() for h in out.hidden_states]
        blocks = load_blocks(MODEL, self.cfg, 0, 2)
        runner = BlockRunner(self.cfg, blocks, 0, device="cpu")
        x = self.embed[torch.tensor(self.ids)].float()
        with torch.no_grad():
            got = runner.forward("a", 0, x)
        self.assertLess(float((got - states[2]).abs().max()), 1e-5)

    def test_full_depth_logits_match_transformers(self):
        blocks = load_blocks(MODEL, self.cfg, 0, self.cfg.layers)
        runner = BlockRunner(self.cfg, blocks, 0, device="cpu")
        x = self.embed[torch.tensor(self.ids)].float()
        with torch.no_grad():
            hidden = runner.forward("a", 0, x)
            logits = rms_norm(hidden, self.norm, self.cfg.eps).float() @ self.head.float().t()
        reference_logits, reference_hidden = self.reference.prefill(self.ids)
        self.assertLess(float((logits.numpy() - reference_logits).max()), 2e-4)
        self.assertLess(float((logits.numpy() - reference_logits).max()), 2e-4)
        np.testing.assert_array_equal(logits.argmax(-1).numpy(),
                                      reference_logits.argmax(-1))

    def test_batched_prefill_equals_token_by_token(self):
        blocks = load_blocks(MODEL, self.cfg, 0, 3)
        batched = BlockRunner(self.cfg, blocks, 0, device="cpu")
        sequential = BlockRunner(self.cfg, blocks, 0, device="cpu")
        x = self.embed[torch.tensor(self.ids)].float()
        with torch.no_grad():
            whole = batched.forward("s", 0, x)
            pieces = []
            for position, token in enumerate(self.ids):
                pieces.append(sequential.forward("s", position,
                                                 self.embed[token].reshape(1, -1).float()))
            stepwise = torch.cat(pieces, dim=0)
        self.assertLess(float((whole - stepwise).abs().max()), 1e-4)

    def test_kv_cache_is_per_session(self):
        blocks = load_blocks(MODEL, self.cfg, 0, 1)
        runner = BlockRunner(self.cfg, blocks, 0, device="cpu")
        x = self.embed[torch.tensor(self.ids[:2])].float()
        with torch.no_grad():
            first = runner.forward("a", 0, x)
            other = runner.forward("b", 0, x)
        self.assertLess(float((first - other).abs().max()), 1e-6)
        self.assertEqual(runner.session_positions("a"), 2)
        runner.reset("a")
        self.assertEqual(runner.session_positions("a"), 0)

    def test_position_discontinuity_rejected(self):
        blocks = load_blocks(MODEL, self.cfg, 0, 1)
        runner = BlockRunner(self.cfg, blocks, 0, device="cpu")
        x = self.embed[torch.tensor(self.ids[:1])].float()
        with torch.no_grad():
            runner.forward("a", 0, x)
        with self.assertRaises(ValueError):
            runner.forward("a", 5, x)

    def test_truncate_rolls_back_kv_exactly(self):
        blocks = load_blocks(MODEL, self.cfg, 0, 2)
        runner = BlockRunner(self.cfg, blocks, 0, device="cpu")
        fresh = BlockRunner(self.cfg, blocks, 0, device="cpu")
        x = self.embed[torch.tensor(self.ids[:4])].float()
        with torch.no_grad():
            runner.forward("s", 0, x)
            runner.truncate("s", 2)
            self.assertEqual(runner.session_positions("s"), 2)
            resumed = runner.forward("s", 2, x[2:])
            expected = fresh.forward("s", 0, x)
        # Batched vs split prefill differ by float32 accumulation order only.
        self.assertLess(float((resumed - expected[2:]).abs().max()), 1e-5)

    def test_truncate_rejects_out_of_range(self):
        blocks = load_blocks(MODEL, self.cfg, 0, 1)
        runner = BlockRunner(self.cfg, blocks, 0, device="cpu")
        x = self.embed[torch.tensor(self.ids[:2])].float()
        with torch.no_grad():
            runner.forward("s", 0, x)
        with self.assertRaises(ValueError):
            runner.truncate("s", 5)

    def test_checkpoint_layout_is_row_major_input_by_output(self):
        reader = ShardReader(MODEL)
        weight = reader.get("model.layers.0.self_attn.q_proj.weight")
        self.assertEqual(tuple(weight.shape),
                         (self.cfg.heads * self.cfg.head_dim, self.cfg.hidden))
        blocks = load_blocks(MODEL, self.cfg, 0, 1)
        self.assertEqual(tuple(blocks[0]["q"].shape), (self.cfg.hidden,
                                                       self.cfg.heads * self.cfg.head_dim))


if __name__ == "__main__":
    unittest.main()
