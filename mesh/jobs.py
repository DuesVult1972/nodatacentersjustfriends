"""Job board for the "No Data Centers, Just Friends" chat (2026-11-20).

Every Light or Heavy request becomes a job with a truthful status:

    queued -> processing -> ready | failed | cancelled

`queued` means the job is waiting for a free slot of its kind (Heavy shares the
pooled model's chat slots; Light has its own). The page polls GET /jobs/<id>, so
the user keeps chatting while a Heavy job runs, and a reload does not lose it.
Nothing here invents progress: `text` is exactly what the model has produced.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

STATUSES = ("queued", "processing", "ready", "failed", "cancelled")
KEEP = 200            # finished jobs remembered (oldest dropped first)


class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    mode: str
    messages: list
    max_tokens: int
    conversation_id: str = ""
    context_version: int = 0
    status: str = "queued"
    model: str = ""
    text: str = ""
    tokens: int = 0
    error: str = ""
    note: str = ""                 # why it was routed here (shown to the user)
    progress: str = ""             # split jobs: "2 of 3 parts done" (shown while it works)
    queued_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    done_at: float = 0.0
    cancel: threading.Event = field(default_factory=threading.Event)

    def public(self, position: int | None = None) -> dict:
        out = {"id": self.id, "mode": self.mode, "status": self.status, "model": self.model,
               "text": self.text, "tokens": self.tokens, "error": self.error, "note": self.note,
               "progress": self.progress,
               "conversation_id": self.conversation_id,
               "context_version": self.context_version,
               "queued_at": self.queued_at, "started_at": self.started_at or None,
               "completed_at": self.done_at or None}
        if position is not None:
            out["queue_position"] = position
        return out


class JobBoard:
    """`runners[mode]` is `(messages, max_tokens, emit)`; `emit(text)` raises
    Cancelled once the job is cancelled. `slots[mode]` bounds how many jobs of
    that mode run at once. `available[mode]()` -> (ok, why, model_name): whether
    the mode can take work right now and which model would answer."""

    def __init__(self, runners: dict, slots: dict, available: dict):
        self.runners = runners
        self.slots = slots
        self.available = available
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []
        self.lock = threading.Lock()
        self.opened = time.time()
        self.done = {m: {"jobs": 0, "tokens": 0} for m in runners}   # ready jobs since start

    # -- API -----------------------------------------------------------------
    def submit(self, mode: str, messages: list, max_tokens: int = 256,
               conversation_id: str = "", context_version: int = 0, note: str = "") -> Job:
        if mode not in self.runners:
            raise ValueError(f"unknown mode {mode!r}")
        ok, why, model = self.available[mode]()
        if not ok:
            raise RuntimeError(why)
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("last message must be the user's")
        job = Job(id=uuid.uuid4().hex[:12], mode=mode, messages=messages,
                  max_tokens=max_tokens, conversation_id=conversation_id,
                  context_version=context_version, model=model, note=note)
        with self.lock:
            self.jobs[job.id] = job
            self.order.append(job.id)
            self._trim()
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    # -- split: one request -> parts run at once on the crew -> one answer (Butch 11-23) ------
    # The crew does ~1.9x the work with 2 questions in flight (PC + Mac both busy), so a big
    # request becomes up to 4 independent parts queued together; finished parts appear as they
    # land, then a short summary leads. Runs on the host, so it finishes with the app closed.
    PLAN_PROMPT = (
        "You are Scout, writing work for a stronger AI (the crew), using the request and the "
        "person's answers below. Write:\n"
        "1. main: one excellent prompt for the crew. Include the goal, every fact the person gave, "
        "sensible assumptions stated plainly, and the shape of a great answer (sections, a table "
        "where it helps, length).\n"
        "2. followups: 1 to 3 questions this person will likely want answered NEXT, after the main "
        "answer. The crew must be able to answer them without asking the person anything "
        "(example for a trip plan: \"What if it rains?\"). Each has a short title and the full question.\n"
        "Reply with ONLY JSON, nothing else:\n"
        '{{"main": "...", "followups": [{{"title": "...", "prompt": "..."}}]}}\n\nBrief:\n{brief}')

    def submit_split(self, messages: list, max_tokens: int = 600, conversation_id: str = "",
                     context_version: int = 0) -> Job:
        ok, why, model = self.available["heavy"]()
        if not ok:
            raise RuntimeError(why)
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("last message must be the user's")
        job = Job(id=uuid.uuid4().hex[:12], mode="heavy", messages=messages, max_tokens=max_tokens,
                  conversation_id=conversation_id, context_version=context_version, model=model,
                  note="Scout wrote the crew\u2019s prompt and the follow-ups you\u2019ll likely want, all run at once")
        with self.lock:
            self.jobs[job.id] = job
            self.order.append(job.id)
            self._trim()
        threading.Thread(target=self._run_split, args=(job,), daemon=True).start()
        return job

    def _plan_parts(self, request: str) -> list[tuple[str, str]]:
        """Scout reasons over the brief (thinking on), then writes the main crew prompt and the
        likely follow-ups: [(title, prompt)], main first. Unusable output -> [] (one normal job)."""
        if "light" not in self.runners or not self.available["light"]()[0]:
            return []
        out: list[str] = []

        def emit(t: str) -> None:
            out.append(t)
        emit.restart = lambda: out.clear()
        with self.slots["light"]:
            try:
                self.runners["light"]([{"role": "user", "content": self.PLAN_PROMPT.format(brief=request[-6000:])}],
                                      700, emit)
            except Exception:  # noqa: BLE001 - one normal job
                return []
        text = re.sub(r"<think>[\s\S]*?(</think>|$)", "", "".join(out))
        m = re.search(r"\{[\s\S]*\}", text)
        try:
            plan = json.loads(m.group(0)) if m else {}
        except ValueError:
            return []
        main = str(plan.get("main") or "").strip() if isinstance(plan, dict) else ""
        if len(main) < 20:
            return []
        parts = [("The answer", main[:4000])]
        for f in (plan.get("followups") or [])[:3]:
            if isinstance(f, dict) and str(f.get("prompt") or "").strip():
                title = (str(f.get("title") or "").strip() or "Next")[:80]
                parts.append((title, str(f["prompt"]).strip()[:2000]))
        return parts

    def _run_split(self, job: Job) -> None:
        request = str(job.messages[-1].get("content", ""))
        context = job.messages[:-1]
        with self.lock:
            job.status = "processing"
            job.started_at = time.time()
            job.progress = "Scout is thinking it through and writing the crew\u2019s questions…"
        parts = self._plan_parts(request)
        if len(parts) < 2:                       # no follow-ups: one crew answer (Scout's prompt if any)
            with self.lock:
                if parts:
                    job.messages = context + [{"role": "user", "content": parts[0][1]}]
                job.status = "queued"
                job.progress = ""
                job.note = "Scout wrote the crew's prompt" if parts else ""
            return self._run(job)
        # 11-24: 4 parts at once on a 2-machine crew all finished together after ~6.5 min (every
        # part ran to 600 tokens). Now: main first with one follow-up beside it (2 at once costs a
        # 2-stage crew almost nothing per answer), the rest start as slots free; follow-ups short.
        WINDOW = 2
        FOLLOWUP_TOKENS = min(260, job.max_tokens)
        subs: list = [None] * len(parts)

        def start(k: int) -> None:
            title, prompt = parts[k]
            if k == 0:
                ask, mt = prompt, job.max_tokens
            else:
                ask = (f"Background (the person's original request):\n{request}\n\n---\n{prompt}\n\n"
                       "Answer briefly: under 150 words.")
                mt = FOLLOWUP_TOKENS
            subs[k] = self.submit("heavy", context + [{"role": "user", "content": ask}], max_tokens=mt,
                                  conversation_id=job.conversation_id + f":part{k}",
                                  context_version=job.context_version)
        try:
            for k in range(min(WINDOW, len(parts))):
                start(k)
        except Exception as exc:  # noqa: BLE001
            for sj in subs:
                if sj is not None:
                    sj.cancel.set()
            with self.lock:
                job.error = str(exc)[:300]
            return self._finish(job, "failed")

        def sections(done_only: bool = True) -> str:
            blocks = []
            for k, ((title, _), sj) in enumerate(zip(parts, subs)):
                # the main answer streams as the crew writes it (11-24: it is the longest part, so
                # waiting for it to finish meant reading nothing for 3+ minutes); follow-ups when done
                if sj is not None and (sj.status == "ready" or ((k == 0 or not done_only) and sj.text)):
                    blocks.append(f"### {title}\n\n{sj.text.strip()}")
            return "\n\n".join(blocks)

        nxt = min(WINDOW, len(parts))
        while True:                              # main first; each part shows as it lands
            if job.cancel.is_set():
                for sj in subs:
                    if sj is not None:
                        sj.cancel.set()
                return self._finish(job, "cancelled")
            running = sum(1 for sj in subs if sj is not None and sj.status not in ("ready", "failed", "cancelled"))
            while nxt < len(parts) and running < WINDOW:
                try:
                    start(nxt)
                except Exception:  # noqa: BLE001 - a follow-up that can't start is skipped
                    subs[nxt] = None
                nxt += 1
                running += 1
            n_done = sum(1 for k, sj in enumerate(subs) if k < nxt and (sj is None or sj.status in ("ready", "failed", "cancelled")))
            with self.lock:
                job.text = sections()
                job.tokens = sum(sj.tokens for sj in subs if sj is not None)
                job.progress = f"{n_done} of {len(parts)} answers done (main + {len(parts) - 1} follow-up{'s' if len(parts) > 2 else ''})"
            if n_done == len(parts):
                break
            time.sleep(0.5)
        good = [(p, sj) for p, sj in zip(parts, subs) if sj is not None and sj.status == "ready" and sj.text.strip()]
        if not good:
            with self.lock:
                job.error = "; ".join(sj.error for sj in subs if sj is not None and sj.error)[:300] or "no part finished"
            return self._finish(job, "failed")
        with self.lock:
            job.progress = "All parts done. Writing the short version on top…"
        digest = "\n\n".join(f"{t}:\n{sj.text.strip()[:2500]}" for (t, _), sj in good)
        body = sections()
        # the summary only condenses text already written, so Scout writes it (~17 tok/s on the
        # Mac vs ~2.5 for a lone crew job: 11-23 live test, crew summary took 87 of 189 s)
        summary: list[str] = []

        def emit(t: str) -> None:
            if job.cancel.is_set():
                raise Cancelled()
            summary.append(t)
            shown = re.sub(r"<think>[\s\S]*?(</think>|$)", "", "".join(summary)).strip()
            if shown:
                with self.lock:
                    job.text = f"**In short:** {shown}\n\n{body}"
        emit.restart = lambda: summary.clear()
        mode = "light" if "light" in self.runners and self.available["light"]()[0] else "heavy"
        ask = (f"Request:\n{request}\n\nAnswers to its parts:\n{digest}\n\nWrite a short summary "
               "(3-5 sentences) that answers the request using these. No headings, don't mention "
               "'parts'. /no_think")
        cancelled = False
        with self.slots[mode]:
            try:
                self.runners[mode]([{"role": "user", "content": ask}], 220, emit)
            except Cancelled:
                cancelled = True
            except Exception:  # noqa: BLE001 - the parts alone are still the answer
                summary.clear()
        if cancelled:
            return self._finish(job, "cancelled")
        shown = re.sub(r"<think>[\s\S]*?(</think>|$)", "", "".join(summary)).strip()
        with self.lock:
            job.text = f"**In short:** {shown}\n\n{body}" if shown else body
            job.tokens += len(summary)
            job.progress = ""
        self._finish(job, "ready")

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            pos = None
            if job.status == "queued":
                pos = 1 + sum(1 for j in self.order
                              if j != job_id and self.jobs[j].mode == job.mode
                              and self.jobs[j].status == "queued"
                              and self.jobs[j].queued_at < job.queued_at)
            return job.public(pos)

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job.status in ("ready", "failed", "cancelled"):
                return False
            job.cancel.set()
            return True

    def counts(self) -> dict:
        with self.lock:
            out = {m: {s: 0 for s in ("queued", "processing")} for m in self.runners}
            for j in self.jobs.values():
                if j.status in ("queued", "processing"):
                    out[j.mode][j.status] += 1
            return out

    # -- internals -----------------------------------------------------------
    def _trim(self) -> None:
        done = [j for j in self.order if self.jobs[j].status in ("ready", "failed", "cancelled")]
        while len(self.order) > KEEP and done:
            victim = done.pop(0)
            self.order.remove(victim)
            self.jobs.pop(victim, None)

    def _run(self, job: Job) -> None:
        slot = self.slots[job.mode]
        while not slot.acquire(timeout=0.25):          # queued: waiting for a slot
            if job.cancel.is_set():
                self._finish(job, "cancelled")
                return
        try:
            if job.cancel.is_set():
                self._finish(job, "cancelled")
                return
            with self.lock:
                job.status = "processing"
                job.started_at = time.time()

            def emit(text: str) -> None:
                if job.cancel.is_set():
                    raise Cancelled()
                with self.lock:
                    job.text += text
                    job.tokens += 1

            def restart() -> None:
                """Start the answer over (a runner switching to another engine mid-answer)."""
                with self.lock:
                    job.text = ""
                    job.tokens = 0
            emit.restart = restart

            try:
                self.runners[job.mode](job.messages, job.max_tokens, emit)
                self._finish(job, "ready")
            except Cancelled:
                self._finish(job, "cancelled")
            except Exception as exc:  # noqa: BLE001 - the page shows it
                with self.lock:
                    job.error = str(exc)[:300]
                self._finish(job, "failed")
        finally:
            slot.release()

    def _finish(self, job: Job, status: str) -> None:
        with self.lock:
            job.status = status
            job.done_at = time.time()
            if status == "ready":
                self.done[job.mode]["jobs"] += 1
                self.done[job.mode]["tokens"] += job.tokens
        # every answer logs its speed (11-22: internet vs home Wi-Fi numbers were never recorded)
        secs = (job.done_at - job.started_at) if job.started_at else 0.0
        print(json.dumps({"event": "job_done", "mode": job.mode, "model": job.model, "status": status,
                          "tokens": job.tokens, "seconds": round(secs, 2),
                          "tok_per_s": round(job.tokens / secs, 2) if secs > 0 else None}), flush=True)
