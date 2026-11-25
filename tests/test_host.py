"""Host helpers the fleet uses."""
import unittest


class MatchSavedTests(unittest.TestCase):
    """A device that already holds a slice (same size) gets that slice: no download."""

    def test_devices_get_the_slices_they_hold(self):
        from mesh.host import match_saved_same_size
        have = {"a": {"M:4-8"}, "b": {"M:0-4"}}
        self.assertEqual(match_saved_same_size(["a", "b"], [(0, 4), (4, 8)], have, "M"), ["b", "a"])

    def test_no_saved_slices_keeps_order(self):
        from mesh.host import match_saved_same_size
        self.assertEqual(match_saved_same_size(["a", "b"], [(0, 4), (4, 8)], {}, "M"), ["a", "b"])

    def test_other_models_and_other_sizes_do_not_count(self):
        from mesh.host import match_saved_same_size
        have = {"a": {"X:4-8"}, "b": {"X:0-4"}}
        self.assertEqual(match_saved_same_size(["a", "b"], [(0, 4), (4, 8)], have, "M"), ["a", "b"])
        have = {"a": {"M:3-8"}, "b": {"M:0-3"}}                    # different sizes: no swap
        self.assertEqual(match_saved_same_size(["a", "b"], [(0, 3), (3, 8)], have, "M"), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
