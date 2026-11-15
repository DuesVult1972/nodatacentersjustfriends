"""Native Swift + Metal worker parity and pipeline integration."""
from __future__ import annotations

import json
import secrets
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from mesh.cli import NativeWorkerProcess, make_pipeline
from mesh.coordinator import Coordinator, plan_layers
from mesh.protocol import connect, hello
from mesh.qwen3 import BlockRunner, load_blocks, load_config

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"
BINARY = ROOT / "swift" / "build" / "meshworker-swift"
READY = HAVE = (MODEL / "model.safetensors").exists() and BINARY.exists()
START, END = 13, 18


@unittest.skipUnless(HAVE, "needs Qwen3 checkpoint and swift/build-meshworker")
class NativeWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, _ = load_config(MODEL)

    def _start(self):
        token = secrets.token_urlsafe(24)
        ready = Path(tempfile.mkstemp(suffix=".json")[1])
        ready.unlink()
        proc = subprocess.Popen(
            [str(BINARY), "--model", str(MODEL), "--layers", f"{START}:{END}",
             "--host", "127.0.0.1", "--port", "0", "--token", token,
             "--name", "swift-metal", "--ready-file", str(ready)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.time() + 120
        while time.time() < deadline:
            if ready.exists():
                port = json.loads(ready.read_text())["port"]
                return proc, port, token
            if proc.poll() is not None:
                raise RuntimeError("swift worker died: " + proc.stderr.read())
            time.sleep(0.05)
        proc.kill()
        raise RuntimeError("swift worker did not start")

    def test_blocks_match_torch_reference(self):
        blocks = load_blocks(MODEL, self.cfg, START, END, dtype=torch.float32)
        runner = BlockRunner(self.cfg, blocks, START)
        proc, port, token = self._start()
        try:
            conn = connect("127.0.0.1", port)
            info = hello(conn, token)
            self.assertEqual(info["layers"], [START, END])
            self.assertEqual(info["device"], "apple-metal")
            rng = np.random.default_rng(3)
            worst, position = 0.0, 0
            for batch in (1, 3, 1):
                x = (rng.standard_normal((batch, self.cfg.hidden)) * 0.5).astype(np.float32)
                with torch.no_grad():
                    expected = runner.forward("s", position, torch.from_numpy(x)).numpy()
                _, payload = conn.request(
                    {"op": "forward", "session": "s", "start": position, "n": batch,
                     "token": token}, x.tobytes())
                got = np.frombuffer(payload, dtype="<f4").reshape(batch, self.cfg.hidden)
                worst = max(worst, float(np.abs(got - expected).max()))
                position += batch
            conn.close()
            self.assertLess(worst, 5e-3)
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    def test_rejects_short_activation(self):
        proc, port, token = self._start()
        try:
            conn = connect("127.0.0.1", port)
            hello(conn, token)
            with self.assertRaises(RuntimeError):
                conn.request({"op": "forward", "session": "s", "start": 0, "n": 1,
                              "token": token}, b"\x00" * 8)
            conn.close()
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    def test_native_stage_in_pipeline_matches_reference(self):
        ranges = plan_layers(self.cfg, [1, 1, 1])
        splits = {name: ranges[i] for i, name in enumerate(("mac", "iphone", "ipad"))}
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu", native={"iphone"})
        try:
            from mesh.reference import Reference

            reference = Reference(str(MODEL), dtype=torch.float32)
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids("What is the capital of France?")
            result = coordinator.generate_ids(ids, max_tokens=3, temperature=0.0)
            self.assertEqual(result.tokens[len(ids):], reference.greedy(ids, steps=3))
            devices = {stage["name"]: stage["device"] for stage in result.worker_stats}
            self.assertEqual(devices["iphone"], "apple-metal")
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
