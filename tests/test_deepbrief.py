"""Deep Brief (11-25): Scout plans, wave 1 + blind spot at once, wave 2 carries wave 1's
key facts, the crew writes one brief; the request reaches every part verbatim."""
import threading
import time
import unittest

from mesh import deepbrief
from mesh.jobs import JobBoard


def board(light, heavy, slots=4, hops=3):
    b = _board(light, heavy, slots)
    b.chain_hops = lambda: hops          # a long chain: sections at once (auto mode)
    return b


def _board(light, heavy, slots=4):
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
SKEL = ("<think>x</think>PICK: Fly to Tampa for 5 days\nLOCKED:\n- Budget $3,000\n- Fly CLT to TPA\n"
        "PHASES:\n1. **Getting there** - flights and car\n2. Days in Tampa - what to do each day\n")
NEXT = " **Hotels**: hotels in the chosen area\n2. **Getting there**: duplicate is dropped\n"


class DeepBriefTest(unittest.TestCase):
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
                if "lock its plan" in q:
                    txt = SKEL
                elif "Several writers" in q:
                    txt = "section text $1,500 total" if "Decisions left" in q.split("Several writers")[1] else "section text"
                elif "Write their brief" in q:
                    txt = ("## Recommendation\nFly to Tampa.\n## The plan\nDay 1 TPA airport.\n"
                           "## Things you didn't ask about\n- storms\n## Decisions left to you\n1. dates")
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
        j = b.submit_split([{"role": "user", "content": "Plan a trip to Florida"}], brief_mode="one")
        r = wait(b, j.id)
        self.assertEqual(r["status"], "ready", r)
        self.assertTrue(r["text"].startswith("## Recommendation"))
        self.assertIn("## Decisions left to you", r["text"])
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
        self.assertEqual(len(seen), 7)                                 # 4 + 2 + one brief
        self.assertTrue(all("Plan a trip to Florida" in q for q in seen))
        # selective redo: "budget" touches only the Budget part
        rj = b.submit_revise(j.id, "Our budget is only $2,000")
        rr = wait(b, rj.id)
        self.assertEqual(rr["status"], "ready", rr)
        redone = [q for q in seen[7:] if "Your part:" in q]
        self.assertEqual(len(redone), 1, redone)
        self.assertIn("Budget: typical costs", redone[0])
        self.assertIn("Update from the person: Our budget is only $2,000", redone[0])
        self.assertIn("fact about Getting the", redone[0])                    # kept parts carried
        self.assertIn("### Budget _(redone)_", rr["text"])
        self.assertTrue(rr["text"].startswith("## Recommendation\n\nsection text"))     # revise: skeleton default
        self.assertIn("### 2. Days in Tampa", rr["text"])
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

    def test_skeleton_sections_at_once(self):
        seen, live, lock = [], {"now": 0, "max": 0}, threading.Lock()

        def light(msgs, mt, emit):
            for t in PLAN:
                emit(t)

        def heavy(msgs, mt, emit):
            q = msgs[-1]["content"]
            with lock:
                seen.append((q, mt))
                live["now"] += 1
                live["max"] = max(live["max"], live["now"])
            try:
                if "lock its plan" in q:
                    txt = SKEL
                elif "Several writers" in q:
                    ask = q.split("Several writers are writing the brief's sections at the same time. ")[1]
                    txt = "## Heading the writer added\n" + ask.split(":")[0] + " body"
                    if "Decisions left" in ask:
                        txt += " costs $9,999"
                else:
                    txt = "part\nKEY FACTS:\n- f $3,000"
                for ch in txt:
                    emit(ch)
                    time.sleep(0.003)
            finally:
                with lock:
                    live["now"] -= 1
        b = board(light, heavy)
        r = wait(b, b.submit_split([{"role": "user", "content": "Plan a trip to Florida"}]).id)
        self.assertEqual(r["status"], "ready", r)
        brief = r["text"].split("\n\n---\n\n")[0]
        heads = [l for l in brief.splitlines() if l.startswith("#")]
        self.assertEqual(heads, ["## Recommendation", "## The plan", "### 1. Getting there", "### 2. Days in Tampa",
                                 "## Things you didn't ask about", "## Decisions left to you"])
        self.assertNotIn("Heading the writer added", brief)
        sections = [(q, mt) for q, mt in seen if "Several writers" in q]
        self.assertEqual(len(sections), 5)                          # 2 phases + things + decisions + rec
        self.assertTrue(all("Budget $3,000" in q and "Fly to Tampa for 5 days" in q for q, _ in sections))
        self.assertTrue(all("Plan a trip to Florida" in q for q, _ in sections))
        self.assertEqual([mt for _, mt in sections], [380, 380, 360, 300, 180])   # longest first
        self.assertGreaterEqual(live["max"], 4)                      # sections ran at once

    def test_auto_short_chain_uses_one_writer(self):
        seen = []

        def light(msgs, mt, emit):
            for t in PLAN:
                emit(t)

        def heavy(msgs, mt, emit):
            q = msgs[-1]["content"]
            seen.append(q)
            emit("## Recommendation\nx" if "Write their brief" in q else "p\nKEY FACTS:\n- f")
        b = board(light, heavy, hops=1)
        r = wait(b, b.submit_split([{"role": "user", "content": "Plan a trip"}]).id)
        self.assertEqual(r["status"], "ready", r)
        self.assertTrue(any("Write their brief" in q for q in seen))
        self.assertFalse(any("lock its plan" in q for q in seen))

    def test_parse_skeleton(self):
        p = deepbrief.parse_skeleton(SKEL)
        self.assertEqual(p["pick"], "Fly to Tampa for 5 days")
        self.assertEqual(p["locked"], ["Budget $3,000", "Fly CLT to TPA"])
        self.assertEqual(p["phases"][0], ("Getting there", "flights and car"))
        self.assertIsNone(deepbrief.parse_skeleton("just prose, no plan"))
        cut = deepbrief.parse_skeleton("PICK: Gym in the garage\nLOCKED:\n- $3,000 total\n- rubber floor")
        self.assertEqual(cut["phases"], [("The plan", "the concrete plan in order")])   # cut before PHASES
        self.assertEqual(cut["locked"], ["$3,000 total", "rubber floor"])
        self.assertEqual(deepbrief.new_money("costs $9,999 and $3,000", "Budget $3,000"), ["$9,999"])
        self.assertEqual(deepbrief._clean_section("**Recommendation:**\nGo."), "Go.")

    def test_parse_and_facts(self):
        f = deepbrief.parse_list(PLAN)
        self.assertEqual([x[0] for x in f], ["Getting there", "Where to base", "Budget", "Packing"])
        body, facts = deepbrief.split_facts("body text\n**KEY FACTS:**\n- a\n- b")
        self.assertEqual(body, "body text")
        self.assertIn("- a", facts)


if __name__ == "__main__":
    unittest.main()
