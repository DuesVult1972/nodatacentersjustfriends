"""11-26: a host restart remembers each device's test (no visible tab needed to rejoin)."""
import tempfile
import time
import unittest
from pathlib import Path

from mesh.fleet import DeviceLimits


class RememberTest(unittest.TestCase):
    def test_kept_across_restart_and_ages_out(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "l.json"
            m = {"ms_per_layer": 1.1, "budget_mb": 1945.0, "kind": "desktop", "round_trip_ms": 88.7}
            DeviceLimits(path).remember("mac3", "model.q4", m)
            again = DeviceLimits(path)                       # a restarted host
            self.assertEqual(again.recall("mac3", "model.q4"), m)
            self.assertIsNone(again.recall("mac3", "other.q4"))
            self.assertIsNone(again.recall("mac3", "model.q4", max_age_s=-1))
            again.data["mac3"]["model.q4"]["measured"]["t"] = time.time() - 13 * 3600
            self.assertIsNone(again.recall("mac3", "model.q4"))

    def test_fallbacks_are_not_kept(self):
        with tempfile.TemporaryDirectory() as d:
            lim = DeviceLimits(Path(d) / "l.json")
            lim.remember("pc", "m", {"ms_per_layer": 129.7, "kind": "desktop-webgl", "fell_back": "webgpu"})
            lim.remember("ph", "m", {"ms_per_layer": 1e6, "kind": "no-gpu"})
            self.assertIsNone(lim.recall("pc", "m"))
            self.assertIsNone(lim.recall("ph", "m"))


if __name__ == "__main__":
    unittest.main()
