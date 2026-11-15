"""int8 shards for browser workers: naming, quantisation, range safety."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from mesh.shard import get_shard, quantize_rows, shard_paths

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"
HAVE_MODEL = (MODEL / "model.safetensors").exists()


class QuantisationTests(unittest.TestCase):
    def test_round_trip_error_is_small(self):
        rng = np.random.default_rng(7)
        values = rng.standard_normal((16, 64)).astype(np.float32)
        q, scale = quantize_rows(values)
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(scale.shape, (16,))
        dequantised = q.astype(np.float32) * scale[:, None]
        rel = np.linalg.norm(dequantised - values) / np.linalg.norm(values)
        self.assertLess(rel, 0.05, "int8 per-row error should be a few percent")

    def test_zero_row_does_not_divide_by_zero(self):
        values = np.zeros((3, 8), dtype=np.float32)
        q, scale = quantize_rows(values)
        self.assertTrue(np.all(scale > 0))
        self.assertTrue(np.all(q == 0))

    def test_scale_bounds_the_range(self):
        values = np.array([[1000.0, -1000.0], [1.0, 1.0]], dtype=np.float32)
        q, scale = quantize_rows(values)
        self.assertEqual(int(np.abs(q).max()), 127)
        self.assertAlmostEqual(float(scale[0]), 1000.0 / 127.0, places=4)


class ShardPathTests(unittest.TestCase):
    def test_ranges_have_distinct_filenames(self):
        """Path.with_suffix() used to eat ".0-28" as a suffix, so every range
        collided on one file and a device could receive the wrong layers."""
        cache = Path("/tmp/shard-paths")
        a = shard_paths(cache, "Qwen3-0.6B", 0, 1)
        b = shard_paths(cache, "Qwen3-0.6B", 0, 28)
        c = shard_paths(cache, "Qwen3-0.6B", 13, 28)
        self.assertEqual(len({a[0], b[0], c[0], a[1], b[1], c[1]}), 6)
        self.assertEqual(b[0].name, "Qwen3-0.6B.0-28.json")
        self.assertEqual(b[1].name, "Qwen3-0.6B.0-28.bin")


@unittest.skipUnless(HAVE_MODEL, "Qwen3-0.6B checkpoint not downloaded")
class ServeTests(unittest.TestCase):
    def test_wrong_range_is_rebuilt_not_served(self):
        cache = Path("/tmp/shard-cache-test")
        manifest, blob = get_shard(MODEL, 0, 1, cache)
        self.assertEqual((manifest["start"], manifest["end"], manifest["layers"]), (0, 1, 1))
        self.assertEqual(len(blob), manifest["bytes"])
        other, blob2 = get_shard(MODEL, 0, 2, cache)
        self.assertEqual(other["layers"], 2)
        self.assertGreater(len(blob2), len(blob))

    def test_manifest_lists_the_block_tensors(self):
        manifest, _ = get_shard(MODEL, 0, 1, Path("/tmp/shard-cache-test"))
        keys = [t["key"] for t in manifest["tensors"]]
        self.assertEqual(keys, ["0.q", "0.k", "0.v", "0.o", "0.gate", "0.up", "0.down",
                                "0.in_norm", "0.post_norm", "0.q_norm", "0.k_norm"])
        q = manifest["tensors"][0]
        self.assertEqual(q["quant"], "int8")
        self.assertGreater(q["scale_offset"], q["weight_offset"])


if __name__ == "__main__":
    unittest.main()
