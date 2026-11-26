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
    brief_mode: str = ""           # Deep Brief: "" (default) | one | skeleton | ab (dev A/B)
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

    # -- Deep Brief (Butch 11-25, Decision #179; replaces the 11-23 split jobs) -------------
    # A built request becomes Scout's question plan, answered by the crew in parallel
    # waves (batched: one trip per device per word for the whole wave), then one brief
    # written by the crew. See mesh/deepbrief.py.
    def submit_split(self, messages: list, max_tokens: int = 600, conversation_id: str = "",
                     context_version: int = 0, brief_mode: str = "") -> Job:
        ok, why, model = self.available["heavy"]()
        if not ok:
            raise RuntimeError(why)
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("last message must be the user's")
        job = Job(id=uuid.uuid4().hex[:12], mode="heavy", messages=messages, max_tokens=max_tokens,
                  conversation_id=conversation_id, context_version=context_version, model=model,
                  note="Deep Brief: Scout planned the questions, the crew answered them in parallel waves and wrote your brief",
                  brief_mode=brief_mode if brief_mode in ("one", "skeleton", "ab") else "")
        with self.lock:
            self.jobs[job.id] = job
            self.order.append(job.id)
            self._trim()
        from . import deepbrief
        threading.Thread(target=deepbrief.run, args=(self, job), daemon=True).start()
        return job

    def submit_revise(self, old_id: str, change: str) -> Job:
        """Redo only what `change` touches in a finished Deep Brief (mesh/deepbrief.revise)."""
        with self.lock:
            old = self.jobs.get(old_id)
        if old is None or getattr(old, "deep", None) is None:
            raise ValueError("that answer can't be changed (not a finished Deep Brief on this host)")
        ok, why, model = self.available["heavy"]()
        if not ok:
            raise RuntimeError(why)
        change = str(change).strip()[:600]
        if not change:
            raise ValueError("say what changed")
        job = Job(id=uuid.uuid4().hex[:12], mode="heavy", messages=[{"role": "user", "content": change}],
                  max_tokens=600, conversation_id=old.conversation_id, context_version=old.context_version + 1,
                  model=model, note="Change: only the parts it touches were redone, then the brief was rewritten")
        with self.lock:
            self.jobs[job.id] = job
            self.order.append(job.id)
            self._trim()
        from . import deepbrief
        threading.Thread(target=deepbrief.revise, args=(self, job, old), daemon=True).start()
        return job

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
