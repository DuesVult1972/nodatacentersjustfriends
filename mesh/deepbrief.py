"""Deep Brief (Butch 11-25, Decision #179): one request -> one well-reasoned brief.

    plan     Scout lists what to research (completion style: "Here's what I'll research").
             No questions to the person, no rewrite of their words: every crew prompt
             carries the request verbatim.
    wave 1   3 of Scout's topics + an expert "what you might not have thought of" part,
             all at once on the crew; each part ends with KEY FACTS.
    wave 2   Scout reads wave 1's facts and lists what they unlock; those + leftover
             topics run at once, carrying wave 1's facts.
    brief    skeleton first, then every section at once (Butch 11-26, Decision #183): the
             crew locks the pick, the shared facts and numbers, and the plan's phases in
             ~200 tokens; then Recommendation, each phase, Things you didn't ask about and
             Decisions left to you are written at the same time against that lock, so they
             can't disagree (11-25: two free halves at once contradicted each other), and
             the long serial tail (one 1,100-token writer) becomes skeleton + the longest
             section. NODATACENTERSJUSTFRIENDS_BRIEF=one keeps the single writer.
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
import os
import re
import time

from .friends import REPLY_PREFIX

WAVE = 4               # parts at once = conversations a device page keeps (KV memory)
PART_TOKENS = 380
FACTS_CHARS = 420
PLAN_TOKENS = 260
BRIEF_TOKENS = 1100
BRIEF_MODE = os.environ.get("NODATACENTERSJUSTFRIENDS_BRIEF", "auto")   # auto | skeleton | one
# auto: sections at once only where they pay. 11-26 live on PC 47 + Mac 1 (one network
# device): the single writer took 178-420 s, skeleton + sections 290-468 s (the skeleton
# alone ~80-130 s). Parallel work hides internet trips; with one trip per word there is
# little to hide (crew 4 at once = 2x total there, still not enough to pay the skeleton).
SKELETON_MIN_HOPS = int(os.environ.get("NODATACENTERSJUSTFRIENDS_SKELETON_MIN_HOPS", "3"))
SKELETON_TOKENS = 450      # 11-26 A/B: 2 of 5 skeletons ran out at 280 before PHASES
# section -> tokens; longest first so the 4 chat slots start the long ones and the short
# ones fill slots as they free up (wall time = skeleton + the longest section)
SECTION_TOKENS = {"phase": 380, "things": 360, "decisions": 300, "rec": 180}   # 11-26: 280/220 cut sections mid-sentence
# 11-25 live verdict: one writer. Two halves at once contradicted each other, and a self
# fact-check pasted its commentary into the brief and can't catch facts the model invents
# itself. Both were removed in the 11-25 cleanup (git 02205d2^ has them).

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
BRIEF_ONE = _BRIEF_HEAD + (
    "Write their brief: one well-reasoned document, not a list of the parts. Resolve "
    "conflicts between parts. Only real places you are sure of. Exactly these sections:\n"
    "## Recommendation\n(2-4 sentences: what to do and why)\n## The plan\n(the concrete plan "
    "in order, with the numbers that matter; under 350 words)\n## Things you didn't ask about\n"
    "(3-5 bullets from the expert research, each with what to do)\n## Decisions left to you\n"
    "(2-4 numbered choices only the person can make, each with the default the plan assumed). "
    "Keep it consistent: decisions must match the plan above.")
SKELETON = _BRIEF_HEAD + (
    "Before the brief is written in parts, lock its plan so every part agrees. Resolve "
    "conflicts between the research parts here. Only real places you are sure of. Write "
    "exactly this and nothing else:\n"
    "PICK: (the one thing you recommend, one line)\n"
    "LOCKED:\n- (each choice and number every part must use: places, dates, durations, "
    "budget and totals, the key numbers; 4-8 short lines)\n"
    "PHASES:\n1. (short heading) - (what this part of the plan covers)\n"
    "(2 or 3 phases, in the order the person does them)")

_SECTION_HEAD = _BRIEF_HEAD + (
    "The brief's locked plan. Use these exact choices and numbers; never change them and "
    "never add a new total:\nRecommendation: {pick}\n{locked}\nThe plan's phases:\n{phases}\n\n"
    "Several writers are writing the brief's sections at the same time. Never mention the "
    "locked plan, phases, sections or other writers in your text. ")
SECTION_ASK = {
    "rec": "You write only the Recommendation: 2-4 sentences, what to do and why.",
    "phase": ("You write only phase {n} of {of} of the plan: {heading} - {what}. Concrete "
              "steps in order with the numbers that matter. Under 170 words. Nothing from the "
              "other phases."),
    "things": ("You write only 'Things you didn't ask about': 3-5 bullets from the expert "
               "research (risks, costs, timing, rules, smarter alternatives), each with what "
               "to do. Under 170 words."),
    "decisions": ("You write only 'Decisions left to you': 2-4 numbered choices only the person "
                  "can make, each with the default the plan above assumes. Under 120 words."),
}
SECTION_TAIL = " Start directly with the content: no heading, no intro, no closing remarks."


def parse_skeleton(text: str) -> dict | None:
    """The crew's skeleton -> {"pick", "locked": [..], "phases": [(heading, what)]}, or
    None when it isn't usable (then the single writer runs)."""
    t = _strip_think(text)
    pick = re.search(r"PICK\s*:\s*(.+)", t)
    lk = re.search(r"LOCKED\s*:?\s*\n([\s\S]*?)(?:\n\s*PHASES|$)", t)
    ph = re.search(r"PHASES\s*:?\s*\n([\s\S]*)$", t)
    if not pick:
        return None
    locked = [re.sub(r"^[-*•\s]+", "", x).strip() for x in (lk.group(1).splitlines() if lk else [])]
    locked = [x for x in locked if len(x) > 2][:8]
    phases = []
    for line in (re.findall(r"^\s*\d+[.)]\s*(.+)$", ph.group(1), re.M) if ph else []):
        clean = re.sub(r"[*_`#]", "", line).strip()
        m = re.match(r"(.{2,70}?)\s+[-–—:]\s+(.+)", clean)
        phases.append(((m.group(1) if m else clean[:60]).strip().rstrip("."),
                       (m.group(2) if m else clean).strip()))
    if not phases:                   # cut off before PHASES: one phase is still a plan
        phases = [("The plan", "the concrete plan in order")]
    return {"pick": re.sub(r"[*_`]", "", pick.group(1)).strip(), "locked": locked, "phases": phases[:3]}


def _clean_section(text: str) -> str:
    """Drop a heading or label the writer put on top anyway."""
    lines = _strip_think(text).splitlines()
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith("#")
                     or re.match(r"^\**(recommendation|phase \d|things you|decisions left)[^\n]{0,60}:?\**$",
                                 lines[0].strip(), re.I)):
        lines.pop(0)
    return "\n".join(lines).strip()


_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?[kK]?")


def new_money(section: str, known: str) -> list:
    """Dollar figures a section states that the lock and the research never did (logged
    for the A/B: a writer inventing totals is the contradiction we split to avoid)."""
    norm = lambda m: re.sub(r"[\s,$]", "", m).lower()
    have = {norm(m) for m in _MONEY.findall(known)}
    return sorted({m.strip() for m in _MONEY.findall(section) if norm(m) not in have})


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
        mode = getattr(self.job, "brief_mode", "") or BRIEF_MODE
        if mode == "auto":
            hops = getattr(self.board, "chain_hops", lambda: 0)()
            mode = "skeleton" if hops >= SKELETON_MIN_HOPS else "one"
        if mode == "ab":                  # dev A/B: both from the same research, one after the other
            t = time.time()
            one = self.brief_one()
            t_one = time.time() - t
            t = time.time()
            sk = self.brief_skeleton()
            t_sk = time.time() - t
            ab = {"one_s": round(t_one, 1), "skeleton_s": round(t_sk, 1)}
            self.ab = {**ab, "one": one, "skeleton": sk, "stats": getattr(self, "sk_stats", {})}
            print(json.dumps({"event": "brief_ab", **ab, **getattr(self, "sk_stats", {})}), flush=True)
            return f"# A: one writer ({ab['one_s']} s)\n\n{one}\n\n---\n\n# B: skeleton + sections ({ab['skeleton_s']} s)\n\n{sk}"
        if mode == "one":
            return self.brief_one()
        return self.brief_skeleton()

    def _facts_block(self) -> str:
        good = self.good()
        return "\n\n".join(f"{p['title']}:\n{split_facts(p['text'])[1]}" for p in good)[:2800]

    def brief_one(self) -> str:
        """One writer for the whole brief; streams as it's written."""
        one = self.crew(BRIEF_ONE.format(request=self.request, facts=self._facts_block()), BRIEF_TOKENS, "brief")
        self.wait([one], lambda d: self.show("Writing your brief from all the answers…", _strip_think(one.text)))
        return _strip_think(one.text)

    def brief_skeleton(self) -> str:
        """Lock the plan (one short stream), then write every section at once."""
        facts = self._facts_block()
        t0 = time.time()
        sk = self.crew(SKELETON.format(request=self.request, facts=facts), SKELETON_TOKENS, "skeleton")
        self.wait([sk], lambda d: self.show("Locking the plan so every section agrees…"))
        plan = parse_skeleton(sk.text) if sk.status == "ready" else None
        if plan is None:                  # unusable skeleton: the single writer still gives a brief
            print(json.dumps({"event": "skeleton_unusable", "text": _strip_think(sk.text)[:200]}), flush=True)
            self.sk_stats = {"skeleton": "unusable"}
            return self.brief_one()
        skel_s = time.time() - t0
        n = len(plan["phases"])
        head = dict(request=self.request, facts=facts, pick=plan["pick"],
                    locked="\n".join(f"- {x}" for x in plan["locked"]),
                    phases="\n".join(f"{i + 1}. {h} - {w}" for i, (h, w) in enumerate(plan["phases"])))
        jobs = [(f"phase{i + 1}", SECTION_ASK["phase"].format(n=i + 1, of=n, heading=h, what=w),
                 SECTION_TOKENS["phase"]) for i, (h, w) in enumerate(plan["phases"])]
        jobs += [(k, SECTION_ASK[k], SECTION_TOKENS[k]) for k in ("things", "decisions", "rec")]
        subs = {}
        for key, ask, mt in jobs:         # longest first: past the chat slots they queue
            try:
                subs[key] = self.crew(_SECTION_HEAD.format(**head) + ask + SECTION_TAIL, mt, key)
            except Exception:  # noqa: BLE001 - a section that can't start is retried below
                subs[key] = None

        def assemble() -> str:
            txt = lambda k: _clean_section(subs[k].text) if subs.get(k) is not None else ""
            out = ["## Recommendation", txt("rec"), "## The plan"]
            for i, (h, _) in enumerate(plan["phases"]):
                out += [f"### {i + 1}. {h}", txt(f"phase{i + 1}")]
            out += ["## Things you didn't ask about", txt("things"), "## Decisions left to you", txt("decisions")]
            return "\n\n".join(x for x in out if x is not None)

        self.wait(list(subs.values()),
                  lambda d: self.show(f"Writing {len(subs)} sections at once: {d} of {len(subs)} done", assemble()))
        for key, ask, mt in jobs:         # one retry for a section that failed or came back empty
            sj = subs.get(key)
            if sj is None or sj.status != "ready" or not _clean_section(sj.text):
                subs[key] = self.crew(_SECTION_HEAD.format(**head) + ask + SECTION_TAIL, mt, key + "-again")
                self.wait([subs[key]], lambda d: self.show("Rewriting a section that came back empty…", assemble()))
        known = facts + " " + plan["pick"] + " " + head["locked"]
        drift = {k: new_money(_clean_section(sj.text), known) for k, sj in subs.items() if sj is not None}
        drift = {k: v for k, v in drift.items() if v}
        self.sk_stats = {"skeleton_s": round(skel_s, 1), "sections": len(subs), "phases": n,
                         "new_money": drift, "tokens": {k: sj.tokens for k, sj in subs.items() if sj is not None}}
        print(json.dumps({"event": "skeleton_brief", **self.sk_stats,
                          "seconds": round(time.time() - t0, 1)}), flush=True)
        return assemble()

    def finish(self, brief: str, label: str) -> None:
        self.show("", brief)
        good = self.good()
        with self.board.lock:
            self.job.tokens = sum(p["sub"].tokens for p in self.parts if p.get("sub") is not None)
            self.job.progress = ""
            self.job.deep = {"request": self.request, "context": self.context,
                             "parts": [{k: p[k] for k in ("title", "q", "wave", "text")} for p in good]}
            if getattr(self, "ab", None):
                self.job.deep["ab"] = self.ab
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
        r.finish(r.brief(), "deep_brief_done")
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
        r.finish(r.brief(), "deep_revise_done")
    except Cancelled:
        board._finish(job, "cancelled")
