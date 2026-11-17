"""Qwen FP8 checkpoints (e4m3 + 128x128 block scales) read back as floats."""
import json
import tempfile
import unittest
from pathlib import Path

import torch


class FP8Tests(unittest.TestCase):
    def test_block_scaled_fp8_dequantises(self):
        from safetensors.torch import save_file

        from mesh.qwen3 import ShardReader

        torch.manual_seed(0)
        rows, cols = 300, 260                         # not multiples of 128
        w = torch.randn(rows, cols)
        sr, sc = -(-rows // 128), -(-cols // 128)
        # weight_scale_inv per block, as real checkpoints make it: block max / 448
        scale = torch.zeros(sr, sc)
        for i in range(sr):
            for j in range(sc):
                scale[i, j] = w[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128].abs().max() / 448
        full = scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
        q = (w / full).to(torch.float8_e4m3fn)
        d = Path(tempfile.mkdtemp())
        save_file({"layer.weight": q, "layer.weight_scale_inv": scale,
                   "norm.weight": torch.ones(cols, dtype=torch.bfloat16)}, str(d / "m.safetensors"))
        reader = ShardReader(d)
        got = reader.get("layer.weight")
        want = q.float() * full
        self.assertTrue(torch.equal(got, want))
        self.assertLess(float((got - w).norm() / w.norm()), 0.05)   # fp8 is coarse
        self.assertEqual(reader.get("norm.weight").dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
