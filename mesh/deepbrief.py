"""Deep Brief (Butch 11-25, Decision #179): one request -> one well-reasoned brief.

    plan     Scout lists what to research (completion style: "Here's what I'll research").
             No questions to the person, no rewrite of their words: every crew prompt
             carries the request verbatim.
    wave 1   3 of Scout's topics + an expert "what you might not have thought of" part,
             all at once on the crew; each part ends with KEY FACTS.
    wave 2   Scout reads wave 1's facts and lists what they unlock; those + leftover
             topics run at once, carrying wave 1's facts.
    brief    two crew parts at once from every part's facts: (Recommendation + The plan)
             and (Things you didn't ask about + Decisions left to you). 11-25 live run:
             one 900-token brief stream was 42% of the time and hit its cap mid-sentence.
    check    the crew re-reads the brief for claims that are likely wrong (places,
             airports, distances, invented names) and returns exact replacements; the
             ones whose text is found are fixed in place, the rest are listed.
    revise   "budget is $2,000": Scout + a word check pick the parts the change touches;
             only those re-run (one wave, the rest's facts carried), then brief + check.

Parts in a wave decode at the same time, so the batched pipeline (host.HostPipeline
`batching`) carries them in ONE trip per device per word. Nothing here assumes one
machine holds the model: the same code runs the 30B on two devices and the 235B on many.
The device context (fleet.CREW_CTX, 2048 tokens for prompt + answer) sizes every prompt.
"""
from __future__ import annotations

import json
import re
import time

from .friends import REPLY_PREFIX

WAVE = 4               # parts at once = conversations a device page keeps (KV memory)
PART_TOKENS = 380
FACTS_CHARS = 420
PLAN_TOKENS, BRIEF_A_TOKENS, BRIEF_B_TOKENS, CHECK_TOKENS = 260, 760, 480, 320
BRIEF_TOKENS = 1100
# 11-25 live verdict: two halves at once contradicted each other (B offered a Miami day
# A's plan never had) and the self fact-check pasted its own commentary into the brief
# and can't catch facts the model invents itself. Both stay here, off.
SPLIT_BRIEF = False
CHECK = False

# Scout is a 1.7B: told to "plan questions" (JSON, instructions) it wrote questionnaires
# for the person ("What is your budget?"). Completing a research list in its own voice it
# names real research topics (11-25 test, 5 requests): completion beats instructions.
PLAN_PROMPT = ("I'm researching this request for someone: \"{request}\"\nList the 4-6 things "
               "I need to research and work out to give them a great answer (not questions to "
               "ask them)." + REPLY_PREFIX + "Here's what I'll research:\n1.")
NEXT_PROMPT = ("I'm researching this request for someone: \"{request}\"\nWhat I've worked out "
               "so far:\n{facts}\n\nList the 2-3 things to research next that build on these "
               "findings (not questions to ask them)." + REPLY_PREFIX + "Next I'll research:\n1.")
AFFECTED_PROMPT = ("Research parts done for a request:\n{parts}\n\nThe person now says: \"{change}\"\n"
                   "Which parts must be redone because of this? Answer with their numbers."
                   + REPLY_PREFIX + "Parts to redo:")

BLIND_SPOT = ("What would an experienced expert flag about this request that the person "
              "hasn't asked about or likely hasn't thought of? Give the 3-5 that matter most "
              "(risks, costs, timing, rules, smarter alternatives), each with one line on why "
              "and what to do.")

PART_RULES = ("Answer only your part, concretely (names, numbers, ranges where you know them). "
              "Only name real places, businesses and airports you are sure of. Where a detail "
              "about the person is missing, assume something sensible and say so in a few words. "
              "Under 220 words. Then end with a line 'KEY FACTS:' followed by 2-3 short lines "
              "the rest of the plan must know.")

_BRIEF_HEAD = ("The person asked:\n\n{request}\n\nResearch done for them, part by part (key "
               "facts):\n\n{facts}\n\n")
BRIEF_A = _BRIEF_HEAD + (
    "Write the first half of their brief, one well-reasoned document (not a list of the "
    "parts). Resolve conflicts between parts. Only real places you are sure of. Exactly these "
    "sections:\n## Recommendation\n(2-4 sentences: what to do and why)\n## The plan\n(the "
    "concrete plan in order, with the numbers that matter; under 350 words)")
BRIEF_ONE = _BRIEF_HEAD + (
    "Write their brief: one well-reasoned document, not a list of the parts. Resolve "
    "conflicts between parts. Only real places you are sure of. Exactly these sections:\n"
    "## Recommendation\n(2-4 sentences: what to do and why)\n## The plan\n(the concrete plan "
    "in order, with the numbers that matter; under 350 words)\n## Things you didn't ask about\n"
    "(3-5 bullets from the expert research, each with what to do)\n## Decisions left to you\n"
    "(2-4 numbered choices only the person can make, each with the default the plan assumed). "
    "Keep it consistent: decisions must match the plan above.")
BRIEF_B = _BRIEF_HEAD + (
    "Write the second half of their brief. Exactly these sections:\n## Things you didn't ask "
    "about\n(3-5 bullets: what the expert research flagged, each with what to do)\n## "
    "Decisions left to you\n(2-4 numbered choices only the person can make, each with the "
    "default the research assumed)\nUnder 250 words.")
CHECK_PROMPT = (
    "Fact-check this brief. List only statements that are very likely WRONG: a place in the "
    "wrong city or state, a wrong airport code, an invented landmark or business, impossible "
    "distances or travel times, day numbering that contradicts itself. Ignore opinions and "
    "estimates.\n\nBRIEF:\n{brief}\n\nFor each, one line exactly like:\n"
    "WRONG: <exact words copied from the brief> => RIGHT: <corrected words>\n"
    "If nothing is clearly wrong, reply NONE.")


def _strip_think(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?(</think>|$)", "", text).strip()


def parse_list(text: str, cap: int = 6) -> list:
    """Scout's numbered research list -> [(title, part)]. '1. **Market demand**: what...'
    gives title 'Market demand' and the whole line as the part to research."""
    t = _strip_think(text)
    if not t.lstrip().startswith("1."):
        t = "1." + t
    out, seen = [], set()
    for line in re.findall(r"^\s*\d+\.\s*(.+)$", t, re.M):
        clean = re.sub(r"[*_`#]", "", line).strip()
        if len(clean) < 6 or clean.lower() in seen:
            continue
        seen.add(clean.lower())
        m = re.match(r"([^:\-–—]{2,60}?)\s*[:\-–—]\s+(.+)", clean)
        title = (m.group(1) if m else clean[:50]).strip().rstrip(".")
        out.append((title, clean[:500]))
    return out[:cap]


def split_facts(text: str) -> tuple[str, str]:
    """A part's answer -> (body to show, key facts to carry forward)."""
    t = _strip_think(text)
    m = re.search(r"\n\s*\**\s*KEY FACTS\s*:?\**\s*:?", t, re.I)
    if not m:
        return t, t[:FACTS_CHARS]
    body, facts = t[:m.start()].strip(), t[m.end():].strip()
    return body, (facts or body)[:FACTS_CHARS]


def part_prompt(request: str, q: str, carried: str = "") -> str:
    ask = f"The person asked:\n\n{request}\n\n---\nYour part: {q}\n\n"
    if carried:
        ask += f"Already worked out (use it, don't redo it):\n{carried}\n\n"
    return ask + PART_RULES


def parse_check(text: str) -> list[tuple[str, str]]:
    out = []
    for line in _strip_think(text).splitlines():
        m = re.match(r"\s*[-*\d.]*\s*WRONG:\s*(.+?)\s*=>\s*RIGHT:\s*(.+)$", line.strip())
        if m:
            wrong, right = m.group(1).strip().strip('"“”'), m.group(2).strip().strip('"“”')
            right = re.split(r"\s+\(", right)[0].strip().strip('"“”')     # drop "(no error in...)" notes
            if 3 <= len(wrong) <= 200 and wrong != right and "..." not in wrong and \
                    all(wrong != w for w, _ in out):
                out.append((wrong, right))
    return out[:8]


def apply_fixes(brief: str, fixes: list) -> tuple[str, list, list]:
    """Exact-text fixes in place; (new brief, applied, not found)."""
    applied, missed = [], []
    for wrong, right in fixes:
        if wrong in brief:
            brief = brief.replace(wrong, right, 1)
            applied.append((wrong, right))
        else:
            missed.append((wrong, right))
    return brief, applied, missed


_WORD = re.compile(r"[a-z0-9$]{3,}")
_STOP = set("the and for with that this are was not you your has have from into about what which "
            "will can its their they them more most than then also just only very now actually "
            "instead want need".split())


def affected_by_words(change: str, parts: list) -> set:
    """Parts whose title or question shares a meaningful word with the change."""
    cw = {w for w in _WORD.findall(change.lower()) if w not in _STOP}
    return {i for i, p in enumerate(parts)
            if cw & set(_WORD.findall((p["title"] + " " + p["q"]).lower()))}


# ---------------------------------------------------------------------------
class _Run:
    """One Deep Brief job's moving parts (shared by the first run and revisions)."""

    def __init__(self, board, job, request: str, context: list):
        self.board, self.job, self.request, self.context = board, job, request, context
        self.parts: list[dict] = []          # {"title","q","wave","sub","text"}
        self.t0 = time.time()

    def cancelled(self) -> bool:
        return self.job.cancel.is_set()

    def scout(self, prompt: str, max_tokens: int) -> str:
        from .jobs import Cancelled
        b = self.board
        if "light" not in b.runners or not b.available["light"]()[0]:
            return ""
        out: list[str] = []

        def emit(t: str) -> None:
            if self.cancelled():
                raise Cancelled()
            out.append(t)
        emit.restart = lambda: out.clear()
        try:
            with b.slots["light"]:
                b.runners["light"]([{"role": "user", "content": prompt}], max_tokens, emit)
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001 - go on without Scout
            return ""
        return "".join(out)

    def crew(self, prompt: str, max_tokens: int, tag: str):
        return self.board.submit("heavy", self.context + [{"role": "user", "content": prompt}],
                                 max_tokens=max_tokens, conversation_id=self.job.conversation_id + ":" + tag[:24],
                                 context_version=self.job.context_version)

    def notes(self) -> str:
        blocks = []
        for p in self.parts:
            sj = p.get("sub")
            text = sj.text if sj is not None else p.get("text", "")
            body = split_facts(text)[0] if text else ""
            if body:
                live = sj is not None and sj.status not in ("ready", "failed", "cancelled")
                mark = " _(writing…)_" if live else (" _(redone)_" if p.get("redone") else "")
                blocks.append(f"### {p['title']}{mark}\n\n{body}")
        return "\n\n".join(blocks)

    def show(self, progress: str, top: str = "") -> None:
        notes = self.notes()
        text = top
        if notes:
            text = (top + "\n\n---\n\n" if top else "") + "## Working notes\n\n" + notes
        with self.board.lock:
            self.job.progress = progress
            self.job.text = text

    def wait(self, subs: list, progress) -> None:
        from .jobs import Cancelled
        while True:
            if self.cancelled():
                for sj in subs:
                    if sj is not None:
                        sj.cancel.set()
                raise Cancelled()
            done = sum(1 for sj in subs if sj is None or sj.status in ("ready", "failed", "cancelled"))
            progress(done)
            if done == len(subs):
                return
            time.sleep(0.5)

    def good(self) -> list:
        for p in self.parts:
            sj = p.get("sub")
            if sj is not None and sj.status == "ready":
                p["text"] = sj.text
        return [p for p in self.parts if p.get("text", "").strip()]

    def facts(self, parts=None) -> str:
        return "\n".join(f"- {p['title']}: {split_facts(p['text'])[1]}"
                         for p in (parts if parts is not None else self.good()))

    def wave(self, items: list, carried: str, label: str, wave_no: int) -> list:
        new = []
        for title, q in items:
            try:
                sj = self.crew(part_prompt(self.request, q, carried), PART_TOKENS, title)
            except Exception:  # noqa: BLE001 - a part that can't start is skipped
                sj = None
            p = {"title": title, "q": q, "wave": wave_no, "sub": sj, "text": ""}
            self.parts.append(p)
            new.append(p)
        self.wait([p["sub"] for p in new], lambda d: self.show(f"{label}: {d} of {len(new)} answered"))
        return new

    def brief(self) -> str:
        """Both halves at once; streams as they're written."""
        good = self.good()
        facts = "\n\n".join(f"{p['title']}:\n{split_facts(p['text'])[1]}" for p in good)[:2800]
        if not SPLIT_BRIEF:
            one = self.crew(BRIEF_ONE.format(request=self.request, facts=facts), BRIEF_TOKENS, "brief")
            self.wait([one], lambda d: self.show("Writing your brief from all the answers…", _strip_think(one.text)))
            return _strip_think(one.text)
        a = self.crew(BRIEF_A.format(request=self.request, facts=facts), BRIEF_A_TOKENS, "brief-a")
        b = self.crew(BRIEF_B.format(request=self.request, facts=facts), BRIEF_B_TOKENS, "brief-b")

        def top() -> str:
            return "\n\n".join(x for x in (_strip_think(a.text), _strip_think(b.text)) if x)
        self.wait([a, b], lambda d: self.show(f"Writing your brief ({d} of 2 halves done)…", top()))
        return top()

    def check(self, brief: str) -> str:
        if not brief or not CHECK:
            return brief
        self.show("Fact-checking the brief…", brief)
        sj = self.crew(CHECK_PROMPT.format(brief=brief[:4200]), CHECK_TOKENS, "check")
        self.wait([sj], lambda d: None)
        fixes = parse_check(sj.text) if sj.status == "ready" else []
        brief, applied, missed = apply_fixes(brief, fixes)
        note = ""
        if applied or missed:
            lines = [f"- Fixed: “{w}” → “{r}”" for w, r in applied] + \
                    [f"- Flagged: “{w}” (likely “{r}”)" for w, r in missed]
            note = "\n\n## Fact check\n" + "\n".join(lines)
        print(json.dumps({"event": "deep_check", "fixes": len(applied), "flagged": len(missed),
                          "raw": sj.text[:600]}), flush=True)
        return brief + note

    def finish(self, brief: str, label: str) -> None:
        self.show("", brief)
        good = self.good()
        with self.board.lock:
            self.job.tokens = sum(p["sub"].tokens for p in self.parts if p.get("sub") is not None)
            self.job.progress = ""
            self.job.deep = {"request": self.request, "context": self.context,
                             "parts": [{k: p[k] for k in ("title", "q", "wave", "text")} for p in good]}
        print(json.dumps({"event": label, "parts": len(good), "brief": bool(brief),
                          "seconds": round(time.time() - self.t0, 1)}), flush=True)
        self.board._finish(self.job, "ready")


def _start(board, job) -> None:
    with board.lock:
        job.status = "processing"
        job.started_at = time.time()


def run(board, job) -> None:
    """A new Deep Brief (thread target)."""
    from .jobs import Cancelled
    _start(board, job)
    r = _Run(board, job, str(job.messages[-1].get("content", "")).strip(), job.messages[:-1])
    try:
        r.show("Scout is planning what to research…")
        topics = parse_list(r.scout(PLAN_PROMPT.format(request=r.request[-3000:]), PLAN_TOKENS))
        if len(topics) < 2:              # not a real list: the request itself is the part
            topics = [("The answer", r.request)]
        wave1 = topics[:WAVE - 1] + [("What you might not have thought of", BLIND_SPOT)]
        rest = topics[WAVE - 1:]
        plan_s = round(time.time() - r.t0, 1)
        r.wave(wave1, "", f"Wave 1 ({len(wave1)} at once)", 1)
        facts1 = r.facts()
        r.show("Scout is reading wave 1 and picking what to research next…")
        nxt = []
        if facts1 and len(rest) < WAVE:
            nxt = parse_list(r.scout(NEXT_PROMPT.format(request=r.request[-1500:], facts=facts1[:1800]), 200), 3)
        have = {t.lower() for t, _ in wave1 + rest}
        wave2 = (rest + [(t, q) for t, q in nxt if t.lower() not in have])[:WAVE]
        print(json.dumps({"event": "deep_plan", "wave1": [t for t, _ in wave1],
                          "wave2": [t for t, _ in wave2], "plan_s": plan_s}), flush=True)
        if wave2:
            r.wave(wave2, facts1[:1800], f"Wave 2 ({len(wave2)} at once, building on wave 1)", 2)
        if not r.good():
            with board.lock:
                job.error = "; ".join(p["sub"].error for p in r.parts
                                      if p.get("sub") is not None and p["sub"].error)[:300] or "no part finished"
            return board._finish(job, "failed")
        r.finish(r.check(r.brief()), "deep_brief_done")
    except Cancelled:
        board._finish(job, "cancelled")


def revise(board, job, old) -> None:
    """Redo only what a change touches (thread target). `old.deep` holds the first run."""
    from .jobs import Cancelled
    _start(board, job)
    change = str(job.messages[-1].get("content", "")).strip()
    base = old.deep
    request = base["request"] + f"\n\nUpdate from the person: {change}"
    r = _Run(board, job, request, base["context"])
    old_parts = [dict(p) for p in base["parts"]]
    try:
        r.parts = [dict(p) for p in old_parts]
        r.show("Scout is working out which parts this changes…")
        listing = "\n".join(f"{i + 1}. {p['title']}: {split_facts(p['text'])[1][:160]}" for i, p in enumerate(old_parts))
        said = r.scout(AFFECTED_PROMPT.format(parts=listing[:2400], change=change[:300]), 30)
        first = (said.strip().splitlines() or [""])[0]
        picked = {int(n) - 1 for n in re.findall(r"\d+", first) if 0 < int(n) <= len(old_parts)}
        # the 1.7B tends to answer "all of them" (11-25 live: 8 of 8 for a budget + driving
        # change); a pick of most parts is ignored and the word match decides
        if len(picked) > len(old_parts) // 2:
            picked = set()
        hit = picked | affected_by_words(change, old_parts)
        if not hit:                       # nothing obviously touched: redo the follow-on parts
            hit = {i for i, p in enumerate(old_parts) if p["wave"] == 2} or set(range(len(old_parts)))
        keep = [p for i, p in enumerate(old_parts) if i not in hit]
        redo = [(old_parts[i]["title"], old_parts[i]["q"]) for i in sorted(hit)]   # past WAVE: they queue
        print(json.dumps({"event": "deep_revise_plan", "change": change[:80], "scout": sorted(picked),
                          "redo": [t for t, _ in redo], "keep": [p["title"] for p in keep]}), flush=True)
        r.parts = keep
        new = r.wave(redo, r.facts(keep)[:1800], f"Redoing {len(redo)} part(s) the change touches", 3)
        for p in new:
            p["redone"] = True
        order = {p["title"]: i for i, p in enumerate(old_parts)}
        r.parts.sort(key=lambda p: order.get(p["title"], 99))
        r.finish(r.check(r.brief()), "deep_revise_done")
    except Cancelled:
        board._finish(job, "cancelled")
