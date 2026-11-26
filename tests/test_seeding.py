import unittest

from mesh import seeding


class AssignTest(unittest.TestCase):
    def test_first_copy_only_from_the_host(self):
        # nobody holds anything: one copy per layer this round (the host uploads once)
        jobs = seeding.assign([0, 1, 2], {"h1": {"have": set(), "free_mb": 1000},
                                         "h2": {"have": set(), "free_mb": 900}}, 10, copies=2)
        held = sorted(l for v in jobs.values() for l in v)
        self.assertEqual(held, [0, 1, 2])

    def test_second_copy_from_a_helper(self):
        jobs = seeding.assign([0, 1], {"h1": {"have": {0, 1}, "free_mb": 1000},
                                      "h2": {"have": set(), "free_mb": 900}}, 10, copies=2)
        self.assertEqual(jobs, {"h2": [0, 1]})

    def test_room_is_respected(self):
        jobs = seeding.assign([0, 1, 2], {"h1": {"have": set(), "free_mb": 25}}, 10, copies=2)
        self.assertEqual(jobs, {"h1": [0, 1]})

    def test_busy_helper_gets_nothing(self):
        jobs = seeding.assign([0], {"h1": {"have": set(), "free_mb": 0}}, 10)
        self.assertEqual(jobs, {})

    def test_holders(self):
        out = seeding.holders(range(0, 3), {"a": {"m:0-1", "m:2-3"}, "b": {"m:2-3"}}, "m")
        self.assertEqual(out, {"0": ["a"], "2": ["a", "b"]})

    def test_held(self):
        self.assertEqual(seeding.held({"Qwen3-0.6B:5-6", "Qwen3-0.6B:0-3", "other:1-2"}, "Qwen3-0.6B"), [5])


if __name__ == "__main__":
    unittest.main()
