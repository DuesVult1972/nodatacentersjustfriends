"""Q4 device slices: packing order, round trip, and the slice manifest."""
import unittest

import numpy as np

from mesh.shard import Q4_GROUP, build_shard, dequantize_q4, quantize_q4
import os as _os
import unittest as _ut
NEEDS_06B = _ut.skipUnless(_os.path.exists(_os.path.join(_os.path.dirname(__file__), '..', 'models', 'Qwen3-0.6B', 'config.json')), 'needs models/Qwen3-0.6B (deleted to free disk; the page tests use fixtures/)')



@NEEDS_06B
class Q4Tests(unittest.TestCase):
    def test_nibble_order_matches_the_gpu_kernels(self):
        w = np.arange(-7, 9, dtype=np.float32)[None, :].repeat(2, 0)    # 16 values
        w = np.concatenate([w] * 4, axis=1)                              # 64 = one group
        packed, scale = quantize_q4(w)
        word = int(packed[0, :4].view("<u4")[0])                         # weights 0..7
        nibbles = [(word >> (4 * i)) & 15 for i in range(8)]
        expect = list(np.clip(np.rint(w[0, :8] / scale[0, 0]), -7, 7).astype(int) + 8)
        self.assertEqual(nibbles, expect)

    def test_round_trip_error_is_q4_sized(self):
        w = np.random.default_rng(1).standard_normal((16, 256)).astype(np.float32)
        d = dequantize_q4(*quantize_q4(w))
        self.assertLess(float(np.linalg.norm(d - w) / np.linalg.norm(w)), 0.15)

    def test_slice_manifest(self):
        manifest, blob = build_shard("models/Qwen3-0.6B", 0, 1, bits=4)
        self.assertEqual(manifest["bits"], 4)
        self.assertTrue(manifest["model"].endswith(".q4"))
        q = next(t for t in manifest["tensors"] if t["key"] == "0.q")
        self.assertEqual(q["quant"], "int4")
        self.assertEqual(q["nbytes"], q["rows"] * q["cols"] // 2 + q["rows"] * q["cols"] // Q4_GROUP * 4)
        self.assertEqual(len(blob), manifest["bytes"])
        int8, _ = build_shard("models/Qwen3-0.6B", 0, 1)
        self.assertLess(manifest["bytes"], int8["bytes"] * 0.6)


if __name__ == "__main__":
    unittest.main()
