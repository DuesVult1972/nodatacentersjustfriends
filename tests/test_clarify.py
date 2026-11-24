"""Completion-style clarifying questions (11-24): choices + repeat filter helpers."""
import unittest

from mesh.friends import _choices_from, _content_words


class ClarifyHelpersTest(unittest.TestCase):
    def test_choices(self):
        self.assertEqual(_choices_from("Are you a beginner, intermediate, or advanced runner?"),
                         ["Beginner", "Intermediate", "Advanced runner"])
        self.assertEqual(_choices_from("Should it be funny or heartfelt?"), ["Funny", "Heartfelt"])
        self.assertEqual(_choices_from("Are you learning Spanish for travel, study, or work?"),
                         ["Travel", "Study", "Work"])
        self.assertEqual(_choices_from("What is your income?"), [])

    def test_repeat_detected(self):
        q = _content_words("Are you looking for a road trip from Charlotte to Nashville?")
        g = _content_words("Plan a road trip from Charlotte to Nashville")
        self.assertGreaterEqual(len(q & g) / len(q), 0.7)
        q2 = _content_words("What's your budget?")
        self.assertLess(len(q2 & g) / len(q2), 0.7)


if __name__ == "__main__":
    unittest.main()
