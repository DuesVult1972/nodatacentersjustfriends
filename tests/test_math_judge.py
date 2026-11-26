"""11-26: a borderline math check gets re-checked; far off or 3 borderline in a row = ban."""
import types, unittest
from unittest import mock
from mesh import fleet
class J(unittest.TestCase):
    def mk(self):
        f = types.SimpleNamespace(bans=[], checks=[])
        f._ban_math = lambda p, s, w: f.bans.append(p.name)
        f._schedule_check = lambda *a: f.checks.append(a)
        return f
    def test(self):
        f = self.mk(); p = types.SimpleNamespace(name="rtx", dev="d")
        judge = fleet.Fleet._judge if hasattr(fleet, "Fleet") else None
        cls = [c for c in vars(fleet).values() if isinstance(c, type) and hasattr(c, "_judge")][0]
        with mock.patch("threading.Timer") as T:
            cls._judge(f, p, (0, 47), {"ok": False, "cosine": 0.983, "relative_l2": 0.18}, "w")
            self.assertEqual(f.bans, []); self.assertEqual(p.near_misses, 1); T.assert_called_once()
            cls._judge(f, p, (0, 47), {"ok": True}, "w"); self.assertEqual(p.near_misses, 0)
            for _ in range(3): cls._judge(f, p, (0, 47), {"ok": False, "cosine": 0.97, "relative_l2": 0.2}, "w")
            self.assertEqual(f.bans, ["rtx"])
            q = types.SimpleNamespace(name="bad", dev="d")
            cls._judge(f, q, (0, 47), {"ok": False, "cosine": 0.6, "relative_l2": 0.9}, "w")
            self.assertEqual(f.bans, ["rtx", "bad"])
            r = types.SimpleNamespace(name="fx", dev="d")
            cls._judge(f, r, (0, 47), {"ok": False, "cosine": 0.98, "relative_l2": 0.2}, "w", fixed=True)
            self.assertEqual(f.bans, ["rtx", "bad"])
if __name__ == "__main__":
    unittest.main()
