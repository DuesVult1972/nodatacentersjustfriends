"""Every prompt frees its KV cache, and the browser pipeline waits for a dropped
device to rejoin so the coordinator can replay mid-answer."""
from __future__ import annotations

import threading
import time
import types
import unittest
from pathlib import Path

import torch

from mesh.host import HostPipeline, LocalStage, WSStage

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"
HAVE_MODEL = (MODEL / "model.safetensors").exists()


@unittest.skipUnless(HAVE_MODEL, "Qwen3-0.6B checkpoint not downloaded")
class SessionsAreFreedTests(unittest.TestCase):
    def test_more_prompts_than_session_slots(self):
        from mesh.coordinator import Coordinator
        from mesh.qwen3 import BlockRunner, load_blocks, load_config

        cfg, _ = load_config(MODEL)
        blocks = load_blocks(MODEL, cfg, 0, cfg.layers, dtype=torch.float32)
        runner = BlockRunner(cfg, blocks, 0, device="cpu", max_sessions=2)
        pipeline = HostPipeline([LocalStage(runner, (0, cfg.layers))], cfg)
        coordinator = Coordinator(MODEL, pipeline, device="cpu", dtype=torch.float32)
        for i in range(4):   # was: "session limit reached" on the 3rd
            result = coordinator.generate(f"Say the number {i}.", max_tokens=2)
            self.assertTrue(result.tokens)
        self.assertEqual(runner.kv, {})


class RecoverWaitsForRejoinTests(unittest.TestCase):
    def _stage(self):
        stage = WSStage("phone", types.SimpleNamespace(sock=None), (0, 4))
        return stage

    def test_nothing_dropped_means_no_recovery(self):
        stage = self._stage()
        self.assertEqual(HostPipeline([stage]).recover(wait=0.5), [])

    def test_returns_once_the_device_is_back(self):
        stage = self._stage()
        stage._closed = True
        threading.Timer(0.4, lambda: stage.rebind(types.SimpleNamespace(sock=None))).start()
        begin = time.time()
        self.assertEqual(HostPipeline([stage]).recover(wait=5), ["phone"])
        self.assertLess(time.time() - begin, 3)

    def test_gives_up_if_the_device_never_returns(self):
        stage = self._stage()
        stage._closed = True
        self.assertEqual(HostPipeline([stage]).recover(wait=0.5), [])

    def test_disconnected_stage_fails_fast_as_connection_error(self):
        stage = self._stage()
        stage._closed = True
        with self.assertRaises(ConnectionError):
            stage.forward("s", 0, torch.zeros(1, 8))


if __name__ == "__main__":
    unittest.main()
