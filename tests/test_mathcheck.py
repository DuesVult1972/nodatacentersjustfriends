"""Device math check (DEVICE_RULES gap 3): the layer-by-layer reference equals the
whole-slice reference, and the verdict tells a right device from a wrong one."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mesh import gpucheck, mathcheck
from mesh.qwen3 import load_config

MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen3-0.6B"


@unittest.skipUnless((MODEL / "config.json").exists(), "needs models/Qwen3-0.6B")
class MathCheckTest(unittest.TestCase):
    def test_reference_matches_and_verdict_separates(self):
        cfg, _ = load_config(str(MODEL))
        with tempfile.TemporaryDirectory() as d:
            saved, mathcheck.CACHE = mathcheck.CACHE, Path(d)
            try:
                ref = mathcheck.reference(str(MODEL), cfg, "t", 3, 6, 8)
                self.assertTrue(any(Path(d).iterdir()))                  # cached
                again = mathcheck.reference(str(MODEL), cfg, "t", 3, 6, 8)
            finally:
                mathcheck.CACHE = saved
        want = gpucheck.expected(str(MODEL), 3, 6, "quantized")
        self.assertTrue(mathcheck.verdict(ref, want)["ok"])
        np.testing.assert_array_equal(ref, again)
        noisy = ref + np.random.default_rng(1).standard_normal(ref.size).astype(np.float32) * np.abs(ref).mean()
        self.assertFalse(mathcheck.verdict(noisy, want)["ok"])
        self.assertFalse(mathcheck.verdict(np.full_like(ref, np.nan), want)["ok"])


if __name__ == "__main__":
    unittest.main()
