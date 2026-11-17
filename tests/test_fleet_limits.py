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


if __name__ == "__main__":
    unittest.main()
