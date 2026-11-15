"""Cluster file parsing, layer assignment and validation."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from mesh.cluster import load_cluster
from mesh.coordinator import PlanError

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"
HAVE_MODEL = (MODEL / "model.safetensors").exists()
TOKEN = "0123456789abcdefghijklmn"


@unittest.skipUnless(HAVE_MODEL, "Qwen3-0.6B checkpoint not downloaded")
class ClusterFileTests(unittest.TestCase):
    def _write(self, payload) -> Path:
        path = Path("/tmp/test-cluster.json")
        path.write_text(json.dumps(payload))
        return path

    def test_weights_split_contiguous_layers(self):
        path = self._write({
            "model_id": "qwen3-0.6b", "model_path": str(MODEL), "dtype": "float32",
            "nodes": [
                {"name": "mac", "local": True, "device": "mps", "weight": 2},
                {"name": "pc", "host": "10.0.0.5", "port": 9101, "token": TOKEN,
                 "weight": 3},
                {"name": "laptop", "host": "10.0.0.6", "port": 9101, "token": TOKEN,
                 "weight": 1},
            ]})
        cluster, cfg = load_cluster(path)
        ranges = [n.layers for n in cluster.nodes]
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], cfg.layers)
        for (_, end), (start, _) in zip(ranges, ranges[1:]):
            self.assertEqual(end, start, "ranges must be contiguous")
        # The heavier node gets more layers than the lighter one.
        self.assertGreater(ranges[1][1] - ranges[1][0], ranges[2][1] - ranges[2][0])

    def test_explicit_range_plus_implicit_node(self):
        path = self._write({
            "model_path": str(MODEL),
            "nodes": [
                {"name": "mac", "local": True, "layers": [0, 13]},
                {"name": "pc", "host": "10.0.0.5", "port": 9101, "token": TOKEN},
            ]})
        cluster, cfg = load_cluster(path)
        self.assertEqual([n.layers for n in cluster.nodes][1][0], 13)
        self.assertEqual([n.layers for n in cluster.nodes][1][1], cfg.layers)

    def test_memory_budget_is_enforced(self):
        path = self._write({
            "model_path": str(MODEL), "dtype": "float32",
            "nodes": [
                {"name": "mac", "local": True, "layers": [0, 13], "memory_gb": 12},
                {"name": "pc", "host": "10.0.0.5", "port": 9101, "token": TOKEN,
                 "layers": [13, 28], "memory_gb": 1},
            ]})
        with self.assertRaises(PlanError) as caught:
            load_cluster(path)
        self.assertIn("needs", str(caught.exception))

    def test_gap_in_explicit_ranges_is_rejected(self):
        path = self._write({
            "model_path": str(MODEL),
            "nodes": [
                {"name": "mac", "local": True, "layers": [0, 10]},
                {"name": "pc", "host": "10.0.0.5", "port": 9101, "token": TOKEN,
                 "layers": [12, 28]},
            ]})
        with self.assertRaises(PlanError):
            load_cluster(path)

    def test_short_token_rejected(self):
        path = self._write({
            "model_path": str(MODEL),
            "nodes": [
                {"name": "mac", "local": True},
                {"name": "pc", "host": "10.0.0.5", "port": 9101, "token": "short"},
            ]})
        with self.assertRaises(PlanError):
            load_cluster(path)

    def test_too_many_nodes_for_free_layers(self):
        path = self._write({
            "model_path": str(MODEL),
            "nodes": [{"name": "mac", "local": True, "layers": [0, 27]}]
                      + [{"name": f"pc{i}", "host": "10.0.0.5", "port": 9101,
                          "token": TOKEN} for i in range(3)]})
        with self.assertRaises(PlanError):
            load_cluster(path)


if __name__ == "__main__":
    unittest.main()
