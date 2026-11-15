"""End-to-end distributed tests: real weights, real TCP workers, real failover."""
from __future__ import annotations

import unittest
from pathlib import Path

import torch

from mesh.cli import WorkerProcess, make_pipeline
from mesh.coordinator import Coordinator, plan_layers
from mesh.qwen3 import load_config

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"
HAVE_MODEL = (MODEL / "model.safetensors").exists()


@unittest.skipUnless(HAVE_MODEL, "Qwen3-0.6B checkpoint not downloaded")
class DistributedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, _ = load_config(MODEL)
        from mesh.reference import Reference

        cls.reference = Reference(str(MODEL), dtype=torch.float32)
        cls.prompt = "What is the capital of France?"

    def _splits(self):
        ranges = plan_layers(self.cfg, [2, 1.2, 1])
        return {name: ranges[i] for i, name in enumerate(("mac", "iphone", "ipad"))}

    def test_three_stage_pipeline_matches_reference(self):
        splits = self._splits()
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu")
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids(self.prompt)
            result = coordinator.generate_ids(ids, max_tokens=6, temperature=0.0)
            expected = self.reference.greedy(ids, steps=6)
            self.assertEqual(result.tokens[len(ids):], expected)
            # Every stage must have executed its own layers for this request.
            stats = result.worker_stats
            self.assertEqual([s["layers"] for s in stats], [[0, 13], [13, 21], [21, 28]])
            for stage in stats:
                self.assertGreater(stage["layers_executed"], 0)
                self.assertEqual(stage["layer_count"] * stage["tokens_processed"],
                                 stage["layer_tokens"])
            self.assertEqual({s["transport"] for s in stats}, {"in-process", "tcp"})
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_two_concurrent_sessions_are_independent(self):
        splits = self._splits()
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu")
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids_a = coordinator.chat_ids("Name a primary colour.")
            ids_b = coordinator.chat_ids("What is 2 + 2? Answer with a number.")
            solo_a = coordinator.generate_ids(ids_a, max_tokens=4, temperature=0.0)
            solo_b = coordinator.generate_ids(ids_b, max_tokens=4, temperature=0.0)

            # Interleave two sessions through the same workers.
            session_a, session_b = "sess-a", "sess-b"
            hidden_a = pipeline.forward(session_a, 0, coordinator.embed[
                torch.tensor(ids_a)].to(coordinator.dtype))
            hidden_b = pipeline.forward(session_b, 0, coordinator.embed[
                torch.tensor(ids_b)].to(coordinator.dtype))
            logits_a = coordinator.logits(hidden_a[-1])
            logits_b = coordinator.logits(hidden_b[-1])
            for step in range(3):
                token_a = int(torch.argmax(logits_a))
                token_b = int(torch.argmax(logits_b))
                self.assertEqual(token_a, solo_a.tokens[len(ids_a) + step])
                self.assertEqual(token_b, solo_b.tokens[len(ids_b) + step])
                hidden_a = pipeline.forward(session_a, len(ids_a) + step,
                                            coordinator.embed[token_a].reshape(1, -1))
                hidden_b = pipeline.forward(session_b, len(ids_b) + step,
                                            coordinator.embed[token_b].reshape(1, -1))
                logits_a = coordinator.logits(hidden_a[-1])
                logits_b = coordinator.logits(hidden_b[-1])
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_worker_loss_fails_over_to_replica(self):
        splits = self._splits()
        standby = {"iphone-replica": splits["iphone"]}
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu", standby=standby)
        victim = next(p for p in processes if p.name == "iphone")
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids(self.prompt)
            calls = {"n": 0}

            def on_token(token, text):
                calls["n"] += 1
                if calls["n"] == 2:
                    victim.kill()

            result = coordinator.generate_ids(ids, max_tokens=6, temperature=0.0,
                                              on_token=on_token)
            expected = self.reference.greedy(ids, steps=6)
            self.assertTrue(result.recovered, "no failover recorded")
            self.assertIn("iphone->iphone-replica", result.recovered)
            self.assertEqual(result.tokens[len(ids):], expected)
            names = [stage["name"] for stage in result.worker_stats]
            self.assertIn("iphone-replica", names)
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_worker_loss_during_prefill_recovers(self):
        """A worker that dies before the first token must not double-replay the prompt."""
        splits = self._splits()
        standby = {"iphone-replica": splits["iphone"]}
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu", standby=standby)
        victim = next(p for p in processes if p.name == "iphone")
        try:
            victim.kill()
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids(self.prompt)
            result = coordinator.generate_ids(ids, max_tokens=4, temperature=0.0)
            expected = self.reference.greedy(ids, steps=4)
            self.assertEqual(result.recovered, ["iphone->iphone-replica"])
            self.assertEqual(result.tokens[len(ids):], expected)
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_lost_worker_without_replica_raises(self):
        splits = self._splits()
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu")
        victim = next(p for p in processes if p.name == "ipad")
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids(self.prompt)
            calls = {"n": 0}

            def on_token(token, text):
                calls["n"] += 1
                if calls["n"] == 2:
                    victim.kill()

            with self.assertRaises((RuntimeError, ConnectionError, OSError)):
                coordinator.generate_ids(ids, max_tokens=6, temperature=0.0,
                                         on_token=on_token)
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
