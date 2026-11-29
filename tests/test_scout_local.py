"""Scout on a device: the size/speed rule (config only, no weights)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mesh import scout_local as sl  # noqa: E402
import os as _os
import unittest as _ut
NEEDS_06B = _ut.skipUnless(_os.path.exists(_os.path.join(_os.path.dirname(__file__), '..', 'models', 'Qwen3-0.6B', 'config.json')), 'needs models/Qwen3-0.6B (deleted to free disk; the page tests use fixtures/)')



@NEEDS_06B
class LocalScoutRuleTest(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(light=SimpleNamespace(path=str(ROOT / "models" / "Qwen3-0.6B")), demo=False)

    def test_info_for_qwen3_06b(self):
        inf = sl.info(self.state)
        self.assertTrue(inf["available"])
        self.assertEqual((inf["model"], inf["layers"], inf["hidden"]), ("Qwen3-0.6B.q4", 28, 1024))
        self.assertTrue(250 <= inf["weights_mb"] <= 450, inf["weights_mb"])     # ~300 MB of 4-bit weights
        self.assertGreater(inf["need_mb"], inf["weights_mb"])                     # + KV cache + headroom
        self.assertEqual(inf["eos"], [151645, 151643])

    def test_capable_needs_memory_and_speed(self):
        inf = sl.info(self.state)
        ok, why = sl.capable({"mem": {"tested_mb": inf["need_mb"] + 50}, "ms_per_layer_light": 2.0}, inf)
        self.assertTrue(ok, why)
        ok, why = sl.capable({"mem": {"tested_mb": inf["need_mb"] - 50}, "ms_per_layer_light": 2.0}, inf)
        self.assertFalse(ok)
        self.assertIn("needs", why)
        ok, why = sl.capable({"mem": {"tested_mb": 4000}, "ms_per_layer_light": 9.0}, inf)    # 28 x 9 ms: too slow
        self.assertFalse(ok)
        self.assertIn("ms per word", why)

    def test_no_small_model_or_demo(self):
        self.assertFalse(sl.info(SimpleNamespace(light=None))["available"])
        self.assertFalse(sl.info(SimpleNamespace(light=self.state.light, demo=True))["available"])


if __name__ == "__main__":
    unittest.main()
