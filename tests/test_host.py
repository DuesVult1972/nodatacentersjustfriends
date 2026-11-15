"""Host pipeline: layer assignment and the local-only path."""
from __future__ import annotations

import unittest

from mesh.host import assign_ranges


class AssignRangesTests(unittest.TestCase):
    def test_even_split_leaves_the_rest_to_the_host(self):
        ranges = assign_ranges(["a", "b"], phone_layers=8, total=28)
        self.assertEqual(ranges, [(0, 4), (4, 8)])

    def test_single_worker(self):
        self.assertEqual(assign_ranges(["a"], phone_layers=6, total=28), [(0, 6)])

    def test_no_workers(self):
        self.assertEqual(assign_ranges([], phone_layers=8, total=28), [])

    def test_uneven_phone_layers_give_contiguous_ranges(self):
        ranges = assign_ranges(["a", "b", "c"], phone_layers=9, total=28)
        self.assertEqual(ranges[0][0], 0)
        for (_, end), (start, _) in zip(ranges, ranges[1:]):
            self.assertEqual(end, start)
        self.assertLessEqual(ranges[-1][1], 28)


if __name__ == "__main__":
    unittest.main()
