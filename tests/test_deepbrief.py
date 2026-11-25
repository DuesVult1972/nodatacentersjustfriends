"""Deep Brief (11-25): Scout plans, wave 1 + blind spot at once, wave 2 carries wave 1's
key facts, the crew writes one brief; the request reaches every part verbatim."""
import threading
import time
import unittest

from mesh import deepbrief
from mesh.jobs import JobBoard


def board(light, heavy, slots=4):
    return JobBoard({"light": light, "heavy": heavy},
                    {"light": threading.BoundedSemaphore(1), "heavy": threading.BoundedSemaphore(slots)},
                    {"light": lambda: (True, "", "L"), "heavy": lambda: (True, "", "H")})


def wait(b, jid):
    for _ in range(400):
        r = b.get(jid)
        if r["status"] in ("ready", "failed", "cancelled"):
            return r
        time.sleep(0.05)
    return r


PLAN = (" **Getting there**: drive or fly from Charlotte\n2. **Where to base**: which Florida area fits\n"
        "3. **Budget**: typical costs\n4. **Packing**: what to bring\n")
NEXT = " **Hotels**: hotels in the chosen area\n2. **Getting there**: duplicate is dropped\n"


class DeepBriefTest(unittest.TestCase):
    def setUp(self):                      # the halves + check paths stay tested while off live
        self._saved = (deepbrief.SPLIT_BRIEF, deepbrief.CHECK)
        deepbrief.SPLIT_BRIEF = deepbrief.CHECK = True

    def tearDown(self):
        deepbrief.SPLIT_BRIEF, deepbrief.CHECK = self._saved

    def test_waves_and_brief(self):
        seen, live = [], {"now": 0, "max": 0}
        lock = threading.Lock()

        scout = []

        def light(msgs, mt, emit):
            scout.append(msgs[-1]["content"])
            for t in (NEXT if "worked out so far" in msgs[-1]["content"] else PLAN):
                emit(t)

        def heavy(msgs, mt, emit):
            q = msgs[-1]["content"]
            seen.append(q)
            with lock:
                live["now"] += 1
                live["max"] = max(live["max"], live["now"])
            try:
                if "first half of their brief" in q:
                    txt = "## Recommendation\nFly to Tampa.\n## The plan\nDay 1 PDK airport."
                elif "second half of their brief" in q:
                    txt = "## Things you didn't ask about\n- storms\n## Decisions left to you\n1. dates"
                elif "Fact-check this brief" in q:
                    txt = "WRONG: PDK airport => RIGHT: TPA airport\nWRONG: not in brief => RIGHT: x"
                else:
                    part = q.split("Your part: ")[1].split("\n")[0]
                    txt = f"answer to {part}\nKEY FACTS:\n- fact about {part[:12]}"
                for ch in txt:
                    emit(ch)
                    time.sleep(0.002)
            finally:
                with lock:
                    live["now"] -= 1
        b = board(light, heavy)
        j = b.submit_split([{"role": "user", "content": "Plan a trip to Florida"}])
        r = wait(b, j.id)
        self.assertEqual(r["status"], "ready", r)
        self.assertTrue(r["text"].startswith("## Recommendation"))
        self.assertIn("## Decisions left to you", r["text"])
        self.assertIn("TPA airport", r["text"])                               # fixed in place
        self.assertNotIn("PDK airport.", r["text"].split("## Fact check")[0])
        self.assertIn("Flagged: “not in brief”", r["text"])
        for title in ("Getting there", "Where to base", "Budget", "Packing", "Hotels",
                      "What you might not have thought of"):
            self.assertIn(f"### {title}", r["text"])
        self.assertEqual(r["text"].count("### Getting there"), 1)             # duplicate dropped
        self.assertNotIn("KEY FACTS", r["text"])

        # wave 1 = 3 of Scout's topics + blind spot; Packing (leftover) + Hotels (unlocked) in wave 2
        hotels = next(q for q in seen if "Hotels: hotels in the chosen area" in q)
        self.assertIn("fact about Getting the", hotels)                      # wave 2 carries wave 1
        packing = next(q for q in seen if "Packing: what to bring" in q)
        self.assertIn("Already worked out", packing)
        self.assertIn("fact about Getting the", scout[1])                    # Scout read wave 1
        self.assertGreaterEqual(live["max"], 3)                                 # wave 1 ran at once
        self.assertEqual(len(seen), 9)                                 # 4 + 2 + 2 halves + check
        self.assertTrue(all("Plan a trip to Florida" in q for q in seen if "Fact-check" not in q))
        # selective redo: "budget" touches only the Budget part
        rj = b.submit_revise(j.id, "Our budget is only $2,000")
        rr = wait(b, rj.id)
        self.assertEqual(rr["status"], "ready", rr)
        redone = [q for q in seen[9:] if "Your part:" in q]
        self.assertEqual(len(redone), 1, redone)
        self.assertIn("Budget: typical costs", redone[0])
        self.assertIn("Update from the person: Our budget is only $2,000", redone[0])
        self.assertIn("fact about Getting the", redone[0])                    # kept parts carried
        self.assertIn("### Budget _(redone)_", rr["text"])
        self.assertIn("### Hotels", rr["text"])                                # kept, not redone

    def test_no_scout_plan_still_briefs(self):
        def light(msgs, mt, emit):
            emit("not json")

        def heavy(msgs, mt, emit):
            emit("ok\nKEY FACTS:\n- f")
        b = board(light, heavy)
        r = wait(b, b.submit_split([{"role": "user", "content": "tiny"}]).id)
        self.assertEqual(r["status"], "ready")
        self.assertIn("### The answer", r["text"])
        self.assertIn("### What you might not have thought of", r["text"])

    def test_parse_and_facts(self):
        f = deepbrief.parse_list(PLAN)
        self.assertEqual([x[0] for x in f], ["Getting there", "Where to base", "Budget", "Packing"])
        body, facts = deepbrief.split_facts("body text\n**KEY FACTS:**\n- a\n- b")
        self.assertEqual(body, "body text")
        self.assertIn("- a", facts)


if __name__ == "__main__":
    unittest.main()
