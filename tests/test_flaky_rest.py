"""11-26: a device that drops while loading twice in 30 min rests (no layers) for 30 min."""
import time
import types
import unittest

from mesh import fleet


class FlakyTest(unittest.TestCase):
    def test_rests_after_two_drops(self):
        cls = [c for c in vars(fleet).values() if isinstance(c, type) and hasattr(c, "_note_flaky")][0]
        f = types.SimpleNamespace(peers={"M3": types.SimpleNamespace(dev="m3", name="M3")})
        peer = f.peers["M3"]
        cls._note_flaky(f, ["M3"])
        self.assertFalse(cls._resting(f, peer))
        cls._note_flaky(f, ["M3"])
        self.assertTrue(cls._resting(f, peer))
        f._flaky["m3"] = [time.time() - 1900, time.time() - 1850]   # long ago: back in
        self.assertFalse(cls._resting(f, peer))


if __name__ == "__main__":
    unittest.main()
