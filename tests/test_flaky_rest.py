"""11-26 (Butch): a device that dropped out carries layers again only after staying connected
10 minutes; a new device carries at once."""
import time
import types
import unittest

from mesh import fleet


class ProbationTest(unittest.TestCase):
    def setUp(self):
        self.cls = [c for c in vars(fleet).values() if isinstance(c, type) and hasattr(c, "_note_drop")][0]
        self.f = types.SimpleNamespace(peers={})

    def test_new_device_carries(self):
        self.assertFalse(self.cls._resting(self.f, types.SimpleNamespace(dev="new", name="N", joined=time.time())))

    def test_dropped_device_waits_until_steady(self):
        self.cls._note_drop(self.f, "m3", "M3")
        back = types.SimpleNamespace(dev="m3", name="M3", joined=time.time())          # woke up and rejoined
        self.assertTrue(self.cls._resting(self.f, back))
        back.joined = time.time() - 11 * 60                                             # pretend it stayed 11 min
        self.f._drops["m3"] = back.joined - 5
        self.assertFalse(self.cls._resting(self.f, back))

    def test_everyone_at_once_is_the_hosts_link(self):
        self.cls._note_drop(self.f, "m4", "M4")
        self.cls._note_drop(self.f, "pc", "PC")
        self.assertFalse(self.cls._resting(self.f, types.SimpleNamespace(dev="m4", name="M4", joined=time.time())))
        self.assertFalse(self.cls._resting(self.f, types.SimpleNamespace(dev="pc", name="PC", joined=time.time())))

    def test_partial_load_is_not_a_drop(self):
        self.f.peers = {"PC": types.SimpleNamespace(dev="pc", name="PC", alive=True, joined=time.time())}
        self.cls._note_flaky(self.f, ["PC"])
        self.assertFalse(self.cls._resting(self.f, self.f.peers["PC"]))

    def test_old_drops_forgotten(self):
        self.f._drops = {"m3": time.time() - 3 * 3600}
        self.assertFalse(self.cls._resting(self.f, types.SimpleNamespace(dev="m3", name="M3", joined=time.time())))


if __name__ == "__main__":
    unittest.main()
