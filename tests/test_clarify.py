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


class ChoiceAlreadyGivenTest(unittest.TestCase):
    def test_bread_or_cake_is_answered(self):
        import re
        from mesh.friends import _choices_from
        goal = "How do I bake bread"
        said = " " + re.sub(r"[^a-z0-9$]+", " ", goal.lower()) + " "
        hits = [c for c in _choices_from("Do you want to bake bread or cake?")
                if f" {re.sub(r'[^a-z0-9$]+', ' ', c.lower()).strip()} " in said]
        self.assertTrue(hits)


class SentenceEndTest(unittest.TestCase):
    def test_cases(self):
        from mesh.friends import _sentence_end as e
        t = "your fitness level (e.g., time goal, etc.). That way, I can"
        self.assertEqual(t[:e(t)], "your fitness level (e.g., time goal, etc.).")
        self.assertEqual(e("your preferences:\n- Do you want a budget"), -1)
        t2 = "if you want it in place or return a new string. Let me clarify:"
        self.assertEqual(t2[:e(t2)], "if you want it in place or return a new string.")


if __name__ == "__main__":
    unittest.main()
