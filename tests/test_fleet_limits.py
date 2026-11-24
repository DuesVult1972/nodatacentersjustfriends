"""Learned per-device memory limits (mesh.fleet.DeviceLimits)."""
import tempfile
import time
import unittest
from pathlib import Path

from mesh.fleet import DeviceLimits


class LimitsTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "limits.json"
        self.lim = DeviceLimits(self.path)

    def test_unknown_device_gets_its_budget(self):
        self.assertEqual(self.lim.cap("d", "m", 25), 25)

    def test_crash_with_no_success_halves_when_large(self):
        self.lim.crashed("d", "m", 16)
        self.assertEqual(self.lim.cap("d", "m", 25), 8)
        self.lim.crashed("d", "m", 8)
        self.assertEqual(self.lim.cap("d", "m", 25), 4)

    def test_small_crash_steps_down_one(self):
        self.lim.crashed("d", "m", 3)        # a phone: 3 crashed, 2 is right
        self.assertEqual(self.lim.cap("d", "m", 25), 2)

    def test_a_smaller_success_does_not_pull_it_lower(self):
        self.lim.crashed("d", "m", 3)
        self.lim.loaded("d", "m", 1)
        self.assertEqual(self.lim.cap("d", "m", 25), 2)

    def test_after_a_success_it_stays_at_least_there(self):
        self.lim.crashed("d", "m", 6)
        self.lim.loaded("d", "m", 4)
        self.assertEqual(self.lim.cap("d", "m", 25), 4)

    def test_crash_below_a_past_success_lowers_it(self):
        self.lim.loaded("d", "m", 5)
        self.lim.crashed("d", "m", 4)
        self.assertEqual(self.lim.cap("d", "m", 25), 3)

    def test_crash_at_one_layer_means_standby(self):
        self.lim.crashed("d", "m", 1)
        self.assertEqual(self.lim.cap("d", "m", 25), 0)

    def test_limits_are_per_model_and_survive_a_restart(self):
        self.lim.crashed("d", "m", 4)
        again = DeviceLimits(self.path)
        self.assertEqual(again.cap("d", "m", 25), 3)
        self.assertEqual(again.cap("d", "other", 25), 25)

    def test_a_crash_expires_after_a_day(self):
        self.lim.crashed("d", "m", 4)
        self.lim.data["d"]["m"]["crash_t"] = time.time() - 2 * 86400
        self.assertEqual(self.lim.cap("d", "m", 25), 25)

    def test_loading_more_than_the_crash_clears_it(self):
        self.lim.crashed("d", "m", 4)
        self.lim.loaded("d", "m", 4)
        self.assertEqual(self.lim.cap("d", "m", 25), 25)

    def test_a_crash_teaches_devices_of_the_same_kind(self):
        for dev in ("p1", "p2", "pad"):
            self.lim.set_kind(dev, "ios-webgl" if dev != "pad" else "ios")
        self.lim.crashed("p1", "m", 2)
        self.assertEqual(self.lim.cap("p2", "m", 25), 1)       # same kind
        self.assertEqual(self.lim.cap("pad", "m", 25), 25)     # other kind

    def test_siblings_stay_just_below_the_crash_not_at_what_one_was_given(self):
        for dev in ("p1", "p2", "p3"):
            self.lim.set_kind(dev, "ios")
        self.lim.loaded("p2", "m", 3)
        self.lim.crashed("p1", "m", 8)
        self.assertEqual(self.lim.cap("p2", "m", 25), 7)
        self.assertEqual(self.lim.cap("p3", "m", 25), 7)
        self.assertEqual(self.lim.cap("p3", "m", 25, use_kind=False), 25)

    def test_two_failed_loads_at_one_size_count_as_a_crash(self):
        self.assertFalse(self.lim.load_failed("d", "m", 6))   # once: bad luck
        self.assertEqual(self.lim.cap("d", "m", 25), 25)
        self.assertTrue(self.lim.load_failed("d", "m", 6))    # twice: a limit
        self.assertEqual(self.lim.cap("d", "m", 25), 3)

    def test_a_success_forgets_failed_loads(self):
        self.lim.load_failed("d", "m", 2)
        self.lim.loaded("d", "m", 2)
        self.assertFalse(self.lim.load_failed("d", "m", 2))


class BigDeviceStrikesTest(unittest.TestCase):
    """11-24: a failure below what a big device has proven is a strike, not a limit."""

    def setUp(self):
        import tempfile, os
        self.lim = DeviceLimits(os.path.join(tempfile.mkdtemp(), "l.json"))

    def test_strikes(self):
        self.lim.loaded("pc", "m", 45)
        self.lim.crashed("pc", "m", 20, precise=True)          # a reload mid-load
        self.assertGreaterEqual(self.lim.cap("pc", "m", 45), 45)
        self.lim.crashed("pc", "m", 20, precise=True)          # again within a day
        self.assertEqual(self.lim.cap("pc", "m", 45), 40)       # 90% of best, not 19
        self.lim.loaded("pc", "m", 41)
        self.assertNotIn("strikes", self.lim.data["pc"]["m"])

    def test_climbing_crash_still_teaches(self):
        self.lim.loaded("pc", "m", 10)
        self.lim.crashed("pc", "m", 12, precise=True)
        self.assertEqual(self.lim.cap("pc", "m", 14), 11)


if __name__ == "__main__":
    unittest.main()


class LayerByLayerTests(unittest.TestCase):
    """2026-11-21: devices load one layer at a time and say exactly where they stopped."""

    def setUp(self):
        from types import SimpleNamespace
        self.lim = DeviceLimits(Path(tempfile.mkdtemp()) / "limits.json")
        self.fleet = SimpleNamespace(model_id="m.q4", limits=self.lim, light=None)

    def test_precise_report_is_one_below_even_when_large(self):
        self.lim.crashed("d", "m", 9, precise=True)       # killed loading its 9th layer
        self.assertEqual(self.lim.cap("d", "m", 25), 8)   # not halved to 4

    def test_crash_marker_names_the_layer(self):
        from mesh.fleet import Fleet
        Fleet._note_crash(self.fleet, "d", "m.q4:10-16@13")   # killed while loading layer 13
        self.assertEqual(self.lim.cap("d", "m.q4", 6), 3)     # layers 10, 11, 12 held
        Fleet._note_crash(self.fleet, "e", "m.q4:10-16")      # old page: no layer named
        self.assertEqual(self.lim.cap("e", "m.q4", 6), 3)     # so it can only halve

    def test_partial_load_replans_without_dropping_the_device(self):
        from mesh.fleet import Fleet

        class Peer:
            name, dev, alive = "ipad", "d", True
            lost = None

            def _lost(self, why):
                self.lost = why

        peer = Peer()

        def load(_peer, _span, _scout=False):
            raise RuntimeError("ipad: partial:4: out of GPU memory")

        self.fleet._load = load
        failed = Fleet._load_all(self.fleet, [(peer, (0, 6))])
        self.assertEqual(failed, ["ipad"])
        self.assertIsNone(peer.lost)                         # still connected: it stopped itself
        self.assertEqual(self.lim.cap("d", "m.q4", 6), 4)    # planned at what it proved


class ClimbTests(unittest.TestCase):
    """No fixed ceiling (Butch 11-21): devices climb as loads come out clean, and
    devices of the same model start where their siblings proved."""

    def setUp(self):
        self.lim = DeviceLimits(Path(tempfile.mkdtemp()) / "limits.json")
        for d in ("a", "b"):
            self.lim.set_kind(d, "ios|iPhone 16 Pro")

    def test_climbs_past_the_starting_budget(self):
        start = 4
        for _ in range(2):
            self.lim.loaded("a", "m", start)
        self.assertEqual(self.lim.cap("a", "m", start), 5)      # clean twice: one more
        for _ in range(2):
            self.lim.loaded("a", "m", 5)
        self.assertEqual(self.lim.cap("a", "m", start), 6)
        for _ in range(2):
            self.lim.loaded("a", "m", 16)
        self.assertEqual(self.lim.cap("a", "m", start), 18)     # big slices climb by 1/8

    def test_sibling_of_same_model_starts_where_it_proved(self):
        self.lim.loaded("a", "m", 8)
        self.assertEqual(self.lim.cap("b", "m", 4), 8)
        other = DeviceLimits(self.lim.path)
        other.set_kind("c", "ios|iPhone 11")                    # different model: no head start
        self.assertEqual(other.cap("c", "m", 4), 4)

    def test_crash_while_climbing_goes_one_below(self):
        for _ in range(2):
            self.lim.loaded("a", "m", 8)
        self.assertEqual(self.lim.cap("a", "m", 4), 9)
        self.lim.crashed("a", "m", 9, precise=True)             # killed loading the 9th layer
        self.assertEqual(self.lim.cap("a", "m", 4), 8)
        self.assertEqual(self.lim.cap("b", "m", 4), 8)          # its sibling learned too


class ScoutSizingTests(unittest.TestCase):
    def test_scout_devices_use_own_timing_or_scaled(self):
        from types import SimpleNamespace

        from mesh.fleet import Fleet
        lim = DeviceLimits(Path(tempfile.mkdtemp()) / "limits.json")
        fl = SimpleNamespace(limits=lim, layer_bytes=100_000_000, _key=lambda p: p.dev,
                             light={"cfg": SimpleNamespace(layers=28), "model_id": "s.q4", "layer_bytes": 10_000_000},
                             measured={"a": {"budget_mb": 400, "ms_per_layer": 20.0, "round_trip_ms": 5.0, "kind": "ios",
                                             "scout": {"ms_per_token": 61.6}},
                                       "b": {"budget_mb": 400, "ms_per_layer": 20.0, "round_trip_ms": 5.0, "kind": "ios"},
                                       "c": {"budget_mb": 0, "ms_per_layer": 1.0, "round_trip_ms": 5.0}})
        peers = [SimpleNamespace(name=n, dev=n) for n in "abc"]
        devs = {d.name: d for d in Fleet._scout_devices(fl, peers)}
        self.assertAlmostEqual(devs["a"].ms_per_layer, 61.6 / (1.1 * 28))      # its own Scout timing
        self.assertAlmostEqual(devs["b"].ms_per_layer, 2.0)                      # crew timing x 10 MB / 100 MB
        self.assertEqual(devs["a"].max_layers, 40)                               # 400 MB / 10 MB
        self.assertNotIn("c", devs)                                              # no memory to give


class ServesBothTests(unittest.TestCase):
    """A device that runs Scout for itself is Scout's pool for others too, at no
    memory cost, and keeps its crew slice (Butch 11-21: "that's the whole point")."""

    def setUp(self):
        from types import SimpleNamespace
        self.lim = DeviceLimits(Path(tempfile.mkdtemp()) / "limits.json")
        self.fl = SimpleNamespace(limits=self.lim, layer_bytes=100_000_000, _key=lambda p: p.dev,
            light={"cfg": SimpleNamespace(layers=28), "model_id": "s.q4", "layer_bytes": 10_000_000},
            measured={"strong": {"budget_mb": 50, "ms_per_layer": 5.0, "round_trip_ms": 5.0,
                                 "scout": {"ok": True, "ms_per_token": 30.8}},
                      "weak": {"budget_mb": 400, "ms_per_layer": 20.0, "round_trip_ms": 5.0,
                               "scout": {"ok": False}}})
        self.peers = [SimpleNamespace(name=n, dev=n) for n in ("strong", "weak")]

    def test_whole_scout_at_no_memory_cost(self):
        from mesh.fleet import Fleet
        devs = {d.name: d for d in Fleet._scout_devices(self.fl, self.peers)}
        self.assertEqual(devs["strong"].max_layers, 28)        # its own copy, despite a 50 MB crew budget
        self.assertEqual(devs["weak"].max_layers, 40)          # 400 MB / 10 MB from its budget

    def test_runs_scout_stays_in_the_crew(self):
        from mesh.fleet import Fleet
        self.fl._runs_scout = lambda n, peers: Fleet._runs_scout(self.fl, n, peers)
        self.assertTrue(Fleet._runs_scout(self.fl, "strong", self.peers))
        self.assertFalse(Fleet._runs_scout(self.fl, "weak", self.peers))
