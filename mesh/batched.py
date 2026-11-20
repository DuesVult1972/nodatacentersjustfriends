"""Queued execution with continuous batching (2026-11-20).

Many independent requests share one model: each decode step takes the next token
of EVERY active request and runs them through the layers in ONE pass
(BlockRunner.forward_multi), so the weights -- and, for a mixture-of-experts
model, the chosen experts -- are read once per step instead of once per request.
New requests join as soon as a slot frees (continuous batching); a finished
request leaves at once. Greedy decoding, so every request's tokens can be checked
against running it alone.

This is the Mac-local engine (one BlockRunner holding every layer). The
distributed version needs a multi-session batch op on the device pages.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .qwen3 import GPU_LOCK


@dataclass
class Request:
    rid: str
    ids: list[int]                     # prompt token ids
    max_tokens: int
    arrive_s: float = 0.0              # when it joins the queue (relative to start)
    stop_at_eos: bool = False          # benchmarks fix the output length
    out: list[int] = field(default_factory=list)
    t_admit: float = 0.0
    t_first: float = 0.0
    t_done: float = 0.0
    prefill_ms: float = 0.0


def _sync(device) -> None:
    if str(device).startswith("mps"):
        torch.mps.synchronize()


def run_queue(coord, runner, requests: list[Request], max_batch: int = 16,
              trace=None) -> dict:
    """Serve `requests` (arriving at r.arrive_s) with at most `max_batch` in the
    batch. trace(dict) gets one event per step. Returns timing summary."""
    eos = coord.eos_ids
    pending = sorted(requests, key=lambda r: r.arrive_s)
    active: list[Request] = []
    t0 = time.perf_counter()
    steps = 0
    step_ms: list[tuple[int, float]] = []
    prefill_total = 0.0

    def now() -> float:
        return time.perf_counter() - t0

    def embed(tokens):
        with GPU_LOCK:
            return coord.embed.index_select(0, torch.tensor(tokens, device=coord.device)) \
                .to(runner.dtype)

    while pending or active:
        # admit everything that has arrived, while there is room
        while pending and len(active) < max_batch and pending[0].arrive_s <= now():
            r = pending.pop(0)
            r.t_admit = now()
            tp = time.perf_counter()
            with GPU_LOCK:
                runner.reset(r.rid)
                hid = runner.forward(r.rid, 0, embed(r.ids))
                _sync(runner.device)
            r.prefill_ms = (time.perf_counter() - tp) * 1000.0
            prefill_total += r.prefill_ms
            tok = int(coord.logits(hid[-1:])[0].argmax())
            r.out.append(tok)
            r.t_first = now()
            if len(r.out) >= r.max_tokens or (r.stop_at_eos and tok in eos):
                r.t_done = now()
                with GPU_LOCK:
                    runner.reset(r.rid)
                continue
            active.append(r)
            if trace:
                trace({"event": "admit", "rid": r.rid, "t": round(r.t_admit, 4),
                       "prompt_tokens": len(r.ids), "prefill_ms": round(r.prefill_ms, 2)})
        if not active:
            if pending:                       # idle until the next arrival
                time.sleep(max(0.0, min(0.01, pending[0].arrive_s - now())))
            continue
        # one decode step for every active request, in one pass
        items = [(r.rid, len(r.ids) + len(r.out) - 1) for r in active]
        ts = time.perf_counter()
        with GPU_LOCK:
            hid = runner.forward_multi(items, embed([r.out[-1] for r in active]))
            _sync(runner.device)
        logits = coord.logits(hid)
        ms = (time.perf_counter() - ts) * 1000.0
        steps += 1
        step_ms.append((len(active), ms))
        nxt = logits.argmax(-1).tolist()
        still = []
        for r, tok in zip(active, nxt):
            r.out.append(int(tok))
            if len(r.out) >= r.max_tokens or (r.stop_at_eos and tok in eos):
                r.t_done = now()
                with GPU_LOCK:
                    runner.reset(r.rid)
            else:
                still.append(r)
        if trace:
            trace({"event": "step", "t": round(now(), 4), "batch": len(active),
                   "ms": round(ms, 2)})
        active = still
    wall = now()
    return {"wall_s": wall, "steps": steps, "step_ms": step_ms, "prefill_ms": prefill_total}
