"""Deep Brief (Butch 11-25, Decision #179): one request -> one well-reasoned brief.

    wave 0  Scout (on this host / the asking device) plans the questions: the parts
            that stand alone, and the parts that build on them. No questions to the
            person, no rewrite of their words: every crew prompt carries the request
            verbatim.
    wave 1  every standalone part at once, plus an expert "what hasn't this person
            thought of" part, all on the crew.
    wave 2  the parts that build on wave 1, at once, each carrying wave 1's KEY FACTS.
    wave 3  the crew writes the brief from everything: recommendation, the plan,
            things you didn't ask about, decisions left to you.

Parts in a wave decode at the same time, so the batched pipeline (host.HostPipeline
`batching`) carries all of them in ONE trip per device per word, and groups in flight
keep every device of a pooled model busy. Nothing here assumes one machine holds the
model: the same code runs the 30B on two devices and the 235B on many.

Fixed depth: 4 rounds however many parts. The device context (fleet.CREW_CTX, 2048
tokens for prompt + answer) is the budget every prompt here is sized for.
"""
from __future__ import annotations

import json
import re
import time

WAVE = 4               # parts at once = conversations a device page keeps (KV memory)
PART_TOKENS = 380      # each part's answer
BRIEF_TOKENS = 900     # the final brief
FACTS_CHARS = 420      # one part's KEY FACTS as carried forward

# Scout is a 1.7B: told to "plan questions" (JSON, instructions) it wrote questionnaires
# for the person ("What is your budget?"). Completing a research list in its own voice it
# names real research topics (11-25 test, 5 requests): completion beats instructions.
from .friends import REPLY_PREFIX  # noqa: E402
PLAN_PROMPT = ("I'm researching this request for someone: \"{request}\"\nList the 4-6 things "
               "I need to research and work out to give them a great answer (not questions to "
               "ask them)." + REPLY_PREFIX + "Here's what I'll research:\n1.")
NEXT_PROMPT = ("I'm researching this request for someone: \"{request}\"\nWhat I've worked out "
               "so far:\n{facts}\n\nList the 2-3 things to research next that build on these "
               "findings (not questions to ask them)." + REPLY_PREFIX + "Next I'll research:\n1.")

BLIND_SPOT = ("What would an experienced expert flag about this request that the person "
              "hasn't asked about or likely hasn't thought of? Give the 3-5 that matter most "
              "(risks, costs, timing, rules, smarter alternatives), each with one line on why "
              "and what to do.")

PART_RULES = ("Answer only your part, concretely (names, numbers, ranges where you know them). "
              "Where a detail about the person is missing, assume something sensible and say "
              "so in a few words. Under 220 words. Then end with a line 'KEY FACTS:' followed "
              "by 2-3 short lines the rest of the plan must know.")

BRIEF_PROMPT = (
    "The person asked:\n\n{request}\n\nResearch done for them, part by part (key facts):\n\n"
    "{facts}\n\nWrite their brief: one well-reasoned document, not a list of the parts. "
    "Use these sections:\n"
    "## Recommendation\n(2-4 sentences: what to do and why)\n"
    "## The plan\n(the concrete plan, in order, with the numbers that matter)\n"
    "## Things you didn't ask about\n(what the expert research flagged)\n"
    "## Decisions left to you\n(the 2-4 choices only the person can make, with the default "
    "you assumed)\n"
    "Resolve conflicts between parts instead of repeating them. Be specific."
)


def _strip_think(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?(</think>|$)", "", text).strip()


def parse_list(text: str, cap: int = 6) -> list:
    """Scout's numbered research list -> [(title, part)]. '1. **Market demand**: what...'
    gives title 'Market demand' and the whole line as the part to research."""
    t = "1." + _strip_think(text) if not text.lstrip().startswith("1.") else _strip_think(text)
    out, seen = [], set()
    for line in re.findall(r"^\s*\d+\.\s*(.+)$", t, re.M):
        line = line.strip()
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


def _scout(board, job, prompt: str, max_tokens: int) -> str:
    """One Scout completion ("" when Scout is down or fails)."""
    from .jobs import Cancelled

    if "light" not in board.runners or not board.available["light"]()[0]:
        return ""
    out: list[str] = []

    def emit(t: str) -> None:
        if job.cancel.is_set():
            raise Cancelled()
        out.append(t)
    emit.restart = lambda: out.clear()
    try:
        with board.slots["light"]:
            board.runners["light"]([{"role": "user", "content": prompt}], max_tokens, emit)
    except Cancelled:
        raise
    except Exception:  # noqa: BLE001 - go on without Scout
        return ""
    return "".join(out)


def run(board, job) -> None:
    """Runs on its own thread; `board` is the JobBoard (submit/get/cancel/slots/runners)."""
    from .jobs import Cancelled

    request = str(job.messages[-1].get("content", "")).strip()
    context = job.messages[:-1]          # project note / earlier turns, as every part sees them
    with board.lock:
        job.status = "processing"
        job.started_at = time.time()
    t0 = time.time()
    sections: list[tuple[str, object]] = []      # (title, sub-job) in display order

    def show(progress: str) -> None:
        with board.lock:
            job.progress = progress
            job.text = ("## Working notes\n\n" + notes()) if sections else ""

    def notes() -> str:
        blocks = []
        for title, sj in sections:
            body = split_facts(sj.text)[0] if sj is not None and sj.text else ""
            if body:
                mark = "" if sj.status == "ready" else " _(writing…)_"
                blocks.append(f"### {title}{mark}\n\n{body}")
        return "\n\n".join(blocks)

    def run_wave(parts: list, carried: str, label: str) -> list:
        subs = []
        for title, q in parts:
            try:
                sj = board.submit("heavy", context + [{"role": "user", "content": part_prompt(request, q, carried)}],
                                  max_tokens=PART_TOKENS, conversation_id=job.conversation_id + ":" + title[:20],
                                  context_version=job.context_version)
            except Exception:  # noqa: BLE001 - a part that can't start is skipped
                sj = None
            subs.append(sj)
            sections.append((title, sj))
        while True:
            if job.cancel.is_set():
                for sj in subs:
                    if sj is not None:
                        sj.cancel.set()
                raise Cancelled()
            done = sum(1 for sj in subs if sj is None or sj.status in ("ready", "failed", "cancelled"))
            show(f"{label}: {done} of {len(subs)} answered")
            if done == len(subs):
                return subs
            time.sleep(0.5)

    def facts_of(parts, subs) -> str:
        return "\n".join(f"- {t}: {split_facts(sj.text)[1]}" for (t, _), sj in zip(parts, subs)
                         if sj is not None and sj.status == "ready" and sj.text.strip())

    try:
        # wave 0: Scout lists what to research (the request itself if Scout is down)
        show("Scout is planning what to research…")
        topics = parse_list(_scout(board, job, PLAN_PROMPT.format(request=request[-3000:]), 260))
        if len(topics) < 2:              # not a real list: the request itself is the part
            topics = [("The answer", request)]
        # wave 1 fills the crew's width with the blind-spot part included; the rest of
        # Scout's topics wait for wave 2, where they get wave 1's facts too
        wave1 = topics[:WAVE - 1] + [("What you might not have thought of", BLIND_SPOT)]
        rest = topics[WAVE - 1:]
        plan_s = round(time.time() - t0, 1)
        w1 = run_wave(wave1, "", f"Wave 1 ({len(wave1)} at once)")
        facts1 = facts_of(wave1, w1)
        # wave 2: what wave 1's answers unlock (Scout reads them), plus any leftover topics
        show("Scout is reading wave 1 and picking what to research next…")
        nxt = []
        if facts1 and len(rest) < WAVE:
            nxt = parse_list(_scout(board, job, NEXT_PROMPT.format(request=request[-1500:],
                                                                   facts=facts1[:1800]), 200), 3)
        have = {t.lower() for t, _ in wave1 + rest}
        wave2 = (rest + [(t, q) for t, q in nxt if t.lower() not in have])[:WAVE]
        print(json.dumps({"event": "deep_plan", "wave1": [t for t, _ in wave1],
                          "wave2": [t for t, _ in wave2], "plan_s": plan_s}), flush=True)
        if wave2:
            run_wave(wave2, facts1[:1800], f"Wave 2 ({len(wave2)} at once, building on wave 1)")
    except Cancelled:
        return board._finish(job, "cancelled")

    good = [(t, sj) for t, sj in sections if sj is not None and sj.status == "ready" and sj.text.strip()]
    if not good:
        with board.lock:
            job.error = "; ".join(sj.error for _, sj in sections if sj is not None and sj.error)[:300] or "no part finished"
        return board._finish(job, "failed")

    # wave 3: the crew writes the brief from every part's key facts (streams on top)
    working = notes()
    facts = "\n\n".join(f"{t}:\n{split_facts(sj.text)[1]}" for t, sj in good)
    with board.lock:
        job.progress = "Writing your brief from all the answers…"
    shown = ""
    try:
        sj = board.submit("heavy", context + [{"role": "user", "content": BRIEF_PROMPT.format(
            request=request, facts=facts[:3000])}], max_tokens=BRIEF_TOKENS,
            conversation_id=job.conversation_id + ":brief", context_version=job.context_version)
        while True:
            if job.cancel.is_set():
                sj.cancel.set()
                raise Cancelled()
            shown = _strip_think(sj.text)
            with board.lock:
                job.text = f"{shown}\n\n---\n\n## Working notes\n\n{working}" if shown else f"## Working notes\n\n{working}"
                job.tokens = sum(x.tokens for _, x in good) + sj.tokens
            if sj.status in ("ready", "failed", "cancelled"):
                break
            time.sleep(0.4)
    except Cancelled:
        return board._finish(job, "cancelled")
    except Exception:  # noqa: BLE001 - the working notes alone are still the answer
        pass
    with board.lock:
        job.progress = ""
    print(json.dumps({"event": "deep_brief_done", "parts": len(good), "brief": bool(shown),
                      "seconds": round(time.time() - t0, 1)}), flush=True)
    board._finish(job, "ready")
