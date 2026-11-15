"""End-to-end distributed tests: real weights, real TCP workers, real failover."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from mesh.cli import WorkerProcess, make_pipeline
from mesh.coordinator import Coordinator, plan_layers
from mesh.qwen3 import BlockRunner, load_blocks, load_config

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

    def test_one_worker_hosts_shards_of_two_models(self):
        """A pod member can serve several models; routing is by model id."""
        import json
        import secrets
        import subprocess
        import tempfile
        import time
        from pathlib import Path as _Path

        from mesh.protocol import connect, hello
        from mesh.cli import repo_root

        token = secrets.token_urlsafe(24)
        ready = _Path(tempfile.mkstemp(suffix=".json")[1])
        ready.unlink()
        shares = [f"alpha={MODEL}:0:4", f"beta={MODEL}:4:8"]
        proc = subprocess.Popen(
            [sys.executable, "-m", "mesh.worker", "--share", shares[0],
             "--share", shares[1], "--device", "cpu", "--threads", "2",
             "--name", "pod-node", "--host", "127.0.0.1", "--port", "0",
             "--token", token, "--ready-file", str(ready)],
            cwd=str(repo_root()), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "PYTHONPATH": str(repo_root())})
        try:
            deadline = time.time() + 120
            while not ready.exists():
                if proc.poll() is not None:
                    raise AssertionError("worker died: " + proc.stdout.read())
                if time.time() > deadline:
                    raise AssertionError("worker did not start")
                time.sleep(0.05)
            port = json.loads(ready.read_text())["port"]
            conn = connect("127.0.0.1", port)
            info = hello(conn, token)
            self.assertEqual(sorted(info["models"]), ["alpha", "beta"])
            self.assertEqual(info["models"]["alpha"]["layers"], [0, 4])
            self.assertEqual(info["models"]["beta"]["layers"], [4, 8])

            x = torch.from_numpy(
                np.random.default_rng(1).standard_normal((1, self.cfg.hidden))
                .astype(np.float32))
            for model_id, start, end in (("alpha", 0, 4), ("beta", 4, 8)):
                blocks = load_blocks(MODEL, self.cfg, start, end, dtype=torch.float32)
                expected = BlockRunner(self.cfg, blocks, start).forward(
                    "s", 0, x).numpy()
                _, payload = conn.request(
                    {"op": "forward", "session": "s", "start": 0, "n": 1,
                     "token": token, "model": model_id}, x.numpy().tobytes())
                got = np.frombuffer(payload, dtype="<f4").reshape(1, self.cfg.hidden)
                self.assertLess(float(np.abs(got - expected).max()), 1e-5, model_id)
                conn.request({"op": "reset", "session": "s", "token": token,
                              "model": model_id})

            with self.assertRaises(RuntimeError) as caught:
                conn.request({"op": "forward", "session": "s", "start": 0, "n": 1,
                              "token": token, "model": "gamma"}, x.numpy().tobytes())
            self.assertEqual(caught.exception.code, "unknown_model")
            conn.close()
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            ready.unlink(missing_ok=True)

    def test_speculation_matches_baseline_tokens(self):
        splits = self._splits()
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu")
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu", draft_layers=24)
            ids = coordinator.chat_ids(self.prompt)
            baseline = coordinator.generate_ids(ids, max_tokens=6, temperature=0.0)
            speculative = coordinator.generate_ids(ids, max_tokens=6, temperature=0.0,
                                                   speculate_k=4)
            self.assertEqual(speculative.tokens, baseline.tokens)
            self.assertGreater(speculative.speculation["rounds"], 0)
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_latency_injection_does_not_change_tokens(self):
        splits = self._splits()
        _, fast, fast_processes = make_pipeline(str(MODEL), splits, local="mac",
                                                device_local="cpu")
        _, slow, slow_processes = make_pipeline(str(MODEL), splits, local="mac",
                                                device_local="cpu", latency_ms=15.0)
        try:
            ids = Coordinator(MODEL, fast, device="cpu").chat_ids(self.prompt)
            quick = Coordinator(MODEL, fast, device="cpu").generate_ids(
                ids, max_tokens=3, temperature=0.0)
            slowed = Coordinator(MODEL, slow, device="cpu").generate_ids(
                ids, max_tokens=3, temperature=0.0)
            self.assertEqual(quick.tokens, slowed.tokens)
        finally:
            for proc in fast_processes + slow_processes:
                proc.stop()
            fast.close()
            slow.close()

    def test_worker_loss_during_chunked_prefill_recovers(self):
        """A loss between prefill chunks must replay exactly the executed prefix."""
        splits = self._splits()
        standby = {"iphone-replica": splits["iphone"]}
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu", standby=standby)
        victim = next(p for p in processes if p.name == "iphone")
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids("List five mammals, then five reptiles, "
                                       "then five birds, separated by commas.")
            self.assertGreater(len(ids), 24)
            chunks = {"n": 0}

            def on_prefill(done, total):
                chunks["n"] += 1
                if chunks["n"] == 1 and done < total:
                    victim.kill()

            result = coordinator.generate_ids(ids, max_tokens=4, temperature=0.0,
                                              prefill_chunk=8, on_prefill=on_prefill)
            expected = self.reference.greedy(ids, steps=4)
            self.assertIn("iphone->iphone-replica", result.recovered)
            self.assertEqual(result.tokens[len(ids):], expected)
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_double_failure_aborts_instead_of_corrupting(self):
        splits = self._splits()
        standby = {"iphone-replica": splits["iphone"]}
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu", standby=standby)
        victim = next(p for p in processes if p.name == "iphone")
        replica = next(p for p in processes if p.name == "iphone-replica")
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids(self.prompt)
            calls = {"n": 0}

            def on_token(token, text):
                calls["n"] += 1
                if calls["n"] == 2:
                    victim.kill()
                elif calls["n"] == 3:
                    replica.kill()

            with self.assertRaises((RuntimeError, ConnectionError, OSError)):
                coordinator.generate_ids(ids, max_tokens=6, temperature=0.0,
                                         on_token=on_token)
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_lying_worker_is_quarantined(self):
        splits = self._splits()
        standby = {"iphone-replica": splits["iphone"]}
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu", standby=standby,
                                               corrupt={"iphone": 0.05})
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids(self.prompt)
            result = coordinator.generate_ids(ids, max_tokens=4, temperature=0.0,
                                              verify_every=1)
            expected = self.reference.greedy(ids, steps=4)
            self.assertTrue(any("quarantined" in item for item in result.recovered),
                            result.recovered)
            self.assertEqual(result.tokens[len(ids):], expected)
            quarantined = [s for s in result.worker_stats if s.get("quarantined")]
            self.assertEqual(len(quarantined), 1)
            self.assertGreater(quarantined[0]["verify_max_rel_diff"], 0.02)
        finally:
            for proc in processes:
                proc.stop()
            pipeline.close()

    def test_honest_workers_pass_verification(self):
        splits = self._splits()
        standby = {"iphone-replica": splits["iphone"]}
        _, pipeline, processes = make_pipeline(str(MODEL), splits, local="mac",
                                               device_local="cpu", standby=standby)
        try:
            coordinator = Coordinator(MODEL, pipeline, device="cpu")
            ids = coordinator.chat_ids(self.prompt)
            result = coordinator.generate_ids(ids, max_tokens=3, temperature=0.0,
                                              verify_every=1)
            self.assertEqual(result.recovered, [])
            self.assertFalse(any(s.get("quarantined") for s in result.worker_stats))
            # Only the stage with a replica is shadow-verified; it must have seen
            # every prefill row plus every decoded token.
            verified = {tuple(s["layers"]): s["verified_tokens"]
                        for s in result.worker_stats}
            self.assertGreaterEqual(verified[(13, 21)], len(ids) + 2)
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
