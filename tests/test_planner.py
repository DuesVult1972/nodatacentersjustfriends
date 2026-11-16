"""The placement planner picks devices and layer counts that minimise time per token."""
from __future__ import annotations

import itertools
import unittest

from mesh.planner import Device, PlanError, plan_latency, ranges_from_plan


def brute_force(devices, total, mac_ms, mac_max, mac_min=1):
    best = None
    for split in itertools.product(*[range(0, min(d.max_layers, total) + 1) for d in devices]):
        mac = total - sum(split)
        if not (mac_min <= mac <= mac_max):
            continue
        cost = mac * mac_ms + sum(k * d.ms_per_layer + (d.round_trip_ms if k else 0)
                                  for d, k in zip(devices, split))
        if best is None or cost < best:
            best = cost
    return best


class PlannerTests(unittest.TestCase):
    def test_model_that_fits_the_mac_stays_on_the_mac(self):
        # last night's 4B lesson: phones ~6x slower per layer only slow it down
        devices = [Device("iphone", 12.0, 7, 10.0), Device("ipad", 12.0, 7, 10.0)]
        plan = plan_latency(devices, 36, mac_ms_per_layer=2.0, mac_max_layers=36)
        self.assertEqual(plan["layers"], {"iphone": 0, "ipad": 0})
        self.assertEqual(plan["mac_layers"], 36)

    def test_memory_forces_layers_onto_the_fastest_devices_first(self):
        devices = [Device("slow", 20.0, 10, 10.0), Device("fast", 8.0, 10, 10.0)]
        plan = plan_latency(devices, 30, mac_ms_per_layer=2.0, mac_max_layers=24)
        self.assertEqual(plan["mac_layers"], 24)
        self.assertEqual(plan["layers"], {"slow": 0, "fast": 6})

    def test_round_trip_can_make_a_fast_device_not_worth_it(self):
        # at most 2 layers fit: saves 2 x 3 ms of compute but costs a 15 ms round trip
        devices = [Device("far", 1.0, 2, 15.0)]
        plan = plan_latency(devices, 10, mac_ms_per_layer=4.0, mac_max_layers=10)
        self.assertEqual(plan["layers"], {"far": 0})

    def test_not_enough_memory_is_a_clear_error(self):
        with self.assertRaises(PlanError):
            plan_latency([Device("a", 5.0, 4, 1.0)], 36, 2.0, mac_max_layers=20)

    def test_matches_brute_force_on_random_clusters(self):
        import random

        rng = random.Random(7)
        for _ in range(150):
            devices = [Device(f"d{i}", rng.uniform(2, 30), rng.randint(0, 6), rng.uniform(0, 40))
                       for i in range(rng.randint(1, 4))]
            total = rng.randint(4, 14)
            mac_ms, mac_max = rng.uniform(1, 25), rng.randint(1, 14)
            try:
                plan = plan_latency(devices, total, mac_ms, mac_max)
            except PlanError:
                self.assertIsNone(brute_force(devices, total, mac_ms, mac_max))
                continue
            self.assertAlmostEqual(plan["ms_per_token"], round(brute_force(devices, total, mac_ms, mac_max), 1), places=1)

    def test_ranges_skip_unused_devices(self):
        plan = {"layers": {"a": 4, "b": 0, "c": 3}, "mac_layers": 5}
        names, ranges, first_mac = ranges_from_plan(plan, ["a", "b", "c"])
        self.assertEqual(names, ["a", "c"])
        self.assertEqual(ranges, [(0, 4), (4, 7)])
        self.assertEqual(first_mac, 7)


if __name__ == "__main__":
    unittest.main()
