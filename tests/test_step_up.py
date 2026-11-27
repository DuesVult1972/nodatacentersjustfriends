"""11-26 (b): short of memory -> devices whose test stopped at the browser's guess test higher."""
import types
import unittest

from mesh import fleet


class StepUpTest(unittest.TestCase):
    def test_steps_up_ceiling_devices_only(self):
        cls = [c for c in vars(fleet).values() if isinstance(c, type) and hasattr(c, "_step_up")][0]
        m4 = types.SimpleNamespace(name="M4", dev="m4", alive=True)
        ipad = types.SimpleNamespace(name="iPad", dev="ipad", alive=True)
        safari = types.SimpleNamespace(name="Safari", dev="saf", alive=True)
        measured = {"m4": {"kind": "desktop", "budget_mb": 1945, "mem": {"stop": "ceiling", "tested_mb": 2432}},
                    "ipad": {"kind": "ios", "budget_mb": 358, "mem": {"stop": "ceiling", "tested_mb": 448}},
                    "saf": {"kind": "desktop-webgl", "budget_mb": 900, "mem": {"stop": "ceiling", "tested_mb": 2048}}}
        asked = []

        def probe(peer, ceiling_mb=None):
            asked.append((peer.name, ceiling_mb))
            return {"kind": "desktop", "budget_mb": 3100, "mem": {"stop": "ceiling", "tested_mb": ceiling_mb}}

        remembered = []
        f = types.SimpleNamespace(measured=measured, seats=[], model_id="m",
                                  _alive_peers=lambda: [m4, ipad, safari], _key=lambda p: p.dev, _probe=probe,
                                  limits=types.SimpleNamespace(remember=lambda *a: remembered.append(a)))
        self.assertTrue(cls._step_up(f))
        self.assertEqual(asked, [("M4", 3891)])            # only the graphics-chip desktop, 1.6x
        self.assertEqual(measured["m4"]["budget_mb"], 3100)
        self.assertEqual(len(remembered), 1)
        self.assertFalse(cls._step_up(f))                  # once an hour


if __name__ == "__main__":
    unittest.main()
