"""Streaming speculative decoding ("assembly line"), 2026-11-18.

One prompt keeps every stage of the chain working at once: the Mac drafts the
next words with a small model of the same family and feeds them into the chain
without waiting for answers. Each stage passes its output straight to the next
stage's queue; device stages keep up to `depth` requests in flight, so a device
already holds its next input when it finishes (no idle hop). At the end of the
chain the big model's choice for each position is compared with what was fed:

  * match            -> the word is committed; nothing is sent back
  * miss             -> the big model's word is committed, every in-flight item
                        is dropped (epoch bump) and the chain refills from it

Correctness (greedy, exact mode): every committed word is the big model's own
argmax given the committed prefix, so the text is identical to plain decoding.
KV caches: browser stages write KV by position, so a dropped word's entries are
overwritten by the corrected word before anything later reads them (each stage
runs items in order). The Mac's BlockRunner appends, so the first item of a new
epoch carries `truncate_to` and the Mac stage rewinds before running it.

Options (all off = exact):
  window       words in flight ahead of the last verified one
  lookup       copy-guessing: when the last 3 words appeared before (prompt or
               answer), propose what followed them (free, no model)
  close_enough lossy: accept a fed word if the big model ranks it in its top
               `close_k` and its probability is >= `close_ratio` x the top one
  wan_ms       added one-way delay per network leg (internet emulation)
"""
from __future__ import annotations

import collections
import os
import itertools
import queue
import threading
import time

import torch

from .qwen3 import GPU_LOCK

_STOP = object()


class Drafter:
    """A small model of the same family on the Mac (e.g. Qwen3-0.6B)."""

    def __init__(self, model_dir: str, device: str | None = None):
        from .qwen3 import load_edges
        from .gpucheck import dequantized_blocks
        from .qwen3 import BlockRunner, load_config

        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        cfg, _ = load_config(model_dir)
        dtype = torch.float16 if device == "mps" else torch.float32
        with GPU_LOCK:
            # 4-bit on the Mac (~0.4 GB instead of 1.2 GB): the drafter sits beside
            # the big model's 30 layers, and memory ran out at fp16 (11-18 night)
            blocks = dequantized_blocks(model_dir, 0, cfg.layers, dtype=dtype, device=device,
                                        # NODATACENTERSJUSTFRIENDS_DRAFT_Q4=0: the drafter uses the
                                        # same 8-bit values the crew devices get (11-25: a 4-bit
                                        # drafter disagreed with the 8-bit crew on ~29% of words)
                                        q4mac=(device == "mps" and os.environ.get("NODATACENTERSJUSTFRIENDS_DRAFT_Q4", "1") != "0"))
            self.runner = BlockRunner(cfg, blocks, 0, device=device, dtype=dtype,
                                      max_sessions=4)
            self.embed, self.norm, self.head = load_edges(model_dir, cfg, dtype=dtype,
                                                          device=device)
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.steps = 0

    def _logits(self, hidden):
        x = hidden.float()
        normed = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.eps)) \
            * self.norm.float()
        # guesses only: fp16 is plenty, and widening the 151k-row head every step cost
        # ~39 ms per guess on the Mac (11-25); fp16 ~7 ms
        if self.head.dtype == torch.float16:
            return torch.nn.functional.linear(normed.half(), self.head).float()
        return torch.nn.functional.linear(normed, self.head.float())

    def feed(self, session: str, start: int, tokens: list[int]) -> torch.Tensor:
        """Runs `tokens` at positions start.. and returns the last row's logits."""
        with GPU_LOCK:
            have = self.runner.session_positions(session)
            if have > start:
                self.runner.truncate(session, start)
            index = torch.tensor(tokens, device=self.device)
            hidden = self.embed.index_select(0, index).to(self.dtype)
            out = self.runner.forward(session, start, hidden)
            self.steps += len(tokens)
            return self._logits(out[-1]).cpu()

    def reset(self, session: str) -> None:
        with GPU_LOCK:
            self.runner.reset(session)

    def fork(self, src: str, dst: str, keep: int) -> None:
        with GPU_LOCK:
            self.runner.fork(src, dst, keep)


class _StageWorker:
    """Runs one stage: items in order, output to the next worker's queue."""

    def __init__(self, stage, session: str, out_q: queue.Queue, state: dict,
                 depth: int = 2, wan_ms: float = 0.0):
        self.stage = stage
        self.session = session
        self.in_q: queue.Queue = queue.Queue()
        self.out_q = out_q
        self.state = state                    # shared: {"epoch": int}
        self.depth = max(1, depth)
        self.wan = wan_ms / 1000.0
        self.busy_ms = 0.0
        self.ran = 0
        self.skipped = 0
        self.remote = hasattr(stage, "submit")
        self.threads = []
        if self.remote:
            self.slots = threading.Semaphore(self.depth)
            self.outstanding: queue.Queue = queue.Queue()
            self.threads = [threading.Thread(target=self._send_loop, daemon=True),
                            threading.Thread(target=self._recv_loop, daemon=True)]
        else:
            self.threads = [threading.Thread(target=self._local_loop, daemon=True)]
        for t in self.threads:
            t.start()

    def stop(self) -> None:
        self.in_q.put(_STOP)

    def _stale(self, item) -> bool:
        live = self.state.get("live")
        if live is not None:
            return item["epoch"] not in live
        return item["epoch"] != self.state["epoch"]

    # -- the Mac's own layers (in-process) -----------------------------------
    def _local_loop(self) -> None:
        runner = self.stage.runner
        while True:
            item = self.in_q.get()
            if item is _STOP:
                self.out_q.put(_STOP)
                return
            if self._stale(item):
                self.skipped += 1
                continue
            sess = item.get("session", self.session)
            if item.get("op") == "fork":
                with GPU_LOCK:
                    runner.fork(item["src"], item["dst"], item["keep"])
                self.out_q.put(item)
                continue
            try:
                with GPU_LOCK:
                    keep = item.get("truncate_to")
                    if keep is not None and runner.session_positions(sess) > keep:
                        runner.truncate(sess, keep)
                    t0 = time.perf_counter()
                    out = runner.forward(sess, item["pos"], item["x"])
                    if out.device.type == "mps":
                        torch.mps.synchronize()
                    out = out.float().cpu()
                    self.busy_ms += (time.perf_counter() - t0) * 1000.0
                self.ran += 1
                self.out_q.put(dict(item, x=out))
            except Exception as exc:  # noqa: BLE001 - surface to the coordinator
                self.out_q.put({"error": f"{self.stage.name}: {exc}", "epoch": item["epoch"]})

    # -- a browser device: up to `depth` requests in flight ------------------
    def _send_loop(self) -> None:
        while True:
            item = self.in_q.get()
            if item is _STOP:
                self.outstanding.put(_STOP)
                return
            if self._stale(item):
                self.skipped += 1
                continue
            if item.get("op") == "fork":        # in line behind earlier forwards
                try:
                    self.stage.fork(item["src"], item["dst"], item["keep"])
                except Exception as exc:  # noqa: BLE001
                    self.out_q.put({"error": f"{self.stage.name}: {exc}", "epoch": item["epoch"]})
                    continue
                self.outstanding.put(("fork", item))
                continue
            self.slots.acquire()
            if self.wan:                       # request leg of an internet hop
                due = item["t_in"] + self.wan
                wait = due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            try:
                if hasattr(self.stage, "cancel"):       # a device chain: words carry their lane
                    rid = self.stage.submit(item.get("session", self.session), item["pos"], item["x"],
                                            epoch=item["epoch"])
                else:
                    rid = self.stage.submit(item.get("session", self.session), item["pos"], item["x"])
                self.outstanding.put((rid, item))
            except Exception as exc:  # noqa: BLE001
                self.slots.release()
                self.out_q.put({"error": f"{self.stage.name}: {exc}", "epoch": item["epoch"]})

    def _recv_loop(self) -> None:
        while True:
            entry = self.outstanding.get()
            if entry is _STOP:
                self.out_q.put(_STOP)
                return
            rid, item = entry
            if rid == "fork":                  # keeps its place in the order
                self.out_q.put(item)
                continue
            try:
                out, ms, arrived = self.stage.collect(rid)
                self.busy_ms += ms
                self.ran += 1
                if self.wan:                   # reply leg: due one delay after it arrived
                    wait = arrived + self.wan - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                self.out_q.put(dict(item, x=out, t_in=time.perf_counter()))
            except Exception as exc:  # noqa: BLE001
                self.out_q.put({"error": f"{self.stage.name}: {exc}", "epoch": item["epoch"]})
            finally:
                self.slots.release()


class DraftAdapter:
    """A Drafter (Scout's small model) in the shape Coordinator's k-token speculative
    decoding expects (prefill / step / truncate / layers). 11-25: the assembly line feeds
    one guess per trip (1.13x on the 30B crew, 77% accepted); checking k guesses in ONE
    trip down the chain is the textbook way to save round trips."""

    def __init__(self, drafter: "Drafter", name: str = "scout"):
        self.d = drafter
        self.layers = name

    def reset(self, session: str) -> None:
        with GPU_LOCK:
            self.d.runner.reset(session)

    def truncate(self, session: str, keep: int) -> None:
        with GPU_LOCK:
            if self.d.runner.session_positions(session) > keep:
                self.d.runner.truncate(session, keep)

    def prefill(self, session: str, ids: list[int]):
        with GPU_LOCK:                      # one guessing session at a time: free the old ones
            for old in [k for k in list(getattr(self.d.runner, "kv", {})) if k != session]:
                self.d.runner.reset(old)
        return self.d.feed(session, 0, list(ids))

    def step(self, session: str, position: int, token: int):
        return self.d.feed(session, position, [int(token)])


class ScoutDraft:
    """Scout's own loaded model (friends.LightModel) as the guesser: no second copy in
    memory (11-25: loading a separate 1.7B drafter tripped the host's memory watchdog).
    Uses only sessions it made itself, so Scout's answers to people are untouched."""

    def __init__(self, light):
        self.coord = light.coord
        self.runner = light.coord.pipeline.stages[0].runner
        self.layers = light.name
        self.mine: set = set()

    def reset(self, session: str) -> None:
        with GPU_LOCK:
            self.runner.reset(session)
        self.mine.discard(session)

    def truncate(self, session: str, keep: int) -> None:
        with GPU_LOCK:
            if self.runner.session_positions(session) > keep:
                self.runner.truncate(session, keep)

    def _run(self, session: str, start: int, ids: list[int]):
        with GPU_LOCK:
            if self.runner.session_positions(session) > start:
                self.runner.truncate(session, start)
            index = torch.tensor(ids, device=self.coord.device)
            x = self.coord.embed.index_select(0, index).to(self.runner.dtype)
            out = self.runner.forward(session, start, x)
            return self.coord._logits(out[-1]).cpu()

    def prefill(self, session: str, ids: list[int]):
        for old in list(self.mine):
            if old != session:
                self.reset(old)
        self.mine.add(session)
        return self._run(session, 0, list(ids))

    def step(self, session: str, position: int, token: int):
        return self._run(session, position, [int(token)])


def generate_stream(coord, drafter: Drafter | None, ids: list[int], max_tokens: int = 96,
                    window: int = 6, lookup: bool = True, close_enough: bool = False,
                    close_k: int = 3, close_ratio: float = 0.5, wan_ms: float = 0.0,
                    depth: int = 2, on_token=None, draft_noise: float = 0.0,
                    prefill_chunk: int = 0, spare: bool = False, spare_window: int = 3,
                    fork_conf: float = 0.8, oracle: list | None = None,
                    oracle_hit: float = 1.0) -> dict:
    """Greedy generation with the assembly line. Returns text + statistics.

    oracle / oracle_hit (testing only, 11-25): guesses come from the known plain
    answer, right with probability oracle_hit, so the speed can be measured at any
    hit rate (a real drafter's hit rate is what it is)."""
    from .coordinator import StreamText, session_id

    pipeline = coord.pipeline
    stages = list(pipeline.stages)
    from .host import CHAIN, ChainGroup, _chainable

    if CHAIN["on"] and not spare:
        # 11-25: consecutive devices become one stage reached over the device chain
        grouped, i = [], 0
        while i < len(stages):
            j = i
            while j + 1 < len(stages) and _chainable(stages[j]) and _chainable(stages[j + 1]):
                j += 1
            grouped.append(ChainGroup(stages[i:j + 1]) if j > i else stages[i])
            i = j + 1
        stages = grouped
    session = session_id()
    dsession = session + "-d"
    tokens = list(ids)
    n_prompt = len(ids)
    eos = coord.eos_ids

    state = {"epoch": 0, "live": {0}}         # lane ids whose items are still wanted
    results: queue.Queue = queue.Queue()
    workers: list[_StageWorker] = []
    nxt = results
    for st in reversed(stages):
        # a chain group holds a word per device in flight
        d = depth * len(st.stages) if hasattr(st, "stages") else depth
        w = _StageWorker(st, session, nxt, state, depth=d, wan_ms=wan_ms)
        workers.insert(0, w)
        nxt = w.in_q
    head = workers[0]

    # ---- prompt: chunks flow down the chain together (all stages busy) -----
    t0 = time.perf_counter()
    # enough chunks that every stage has one to work on (~2 per stage), but
    # not tiny ones: each chunk is one hop per device
    chunk = int(prefill_chunk) if prefill_chunk else \
        max(4, -(-len(ids) // (2 * max(1, len(stages)))))
    for off in range(0, len(ids), chunk):
        piece = ids[off:off + chunk]
        with GPU_LOCK:
            x = coord.embed.index_select(0, torch.tensor(piece, device=coord.device)) \
                .to(coord.dtype).float().cpu()
        head.in_q.put({"epoch": 0, "pos": off, "x": x, "t_in": time.perf_counter()})
    if drafter is not None:                    # drafter reads the prompt meanwhile
        dlogits = drafter.feed(dsession, 0, list(ids))
    last = None
    for _ in range(0, len(ids), chunk):
        res = results.get(timeout=300)
        if res is _STOP or "error" in res:
            raise RuntimeError(res.get("error", "chain stopped") if isinstance(res, dict) else "chain stopped")
        last = res
    first = int(torch.argmax(coord.logits(last["x"][-1])).item())
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    stream = StreamText(coord.tokenizer)
    stats = collections.Counter()
    # Two guesses in flight ("spare lane"): where the drafter is unsure, the chain
    # forks -- every stage copies the conversation so far into a second session and
    # the drafter's 2nd choice runs down it (plus a few words after it). Main guess
    # right: the spare is dropped silently. Main guess wrong but the 2nd choice
    # right: switch lanes instead of restarting the whole chain.
    use_spare = bool(spare) and drafter is not None and all(hasattr(st, "fork") for st in stages)
    sessions = [session, session + "-b"]
    dsessions = [dsession, dsession + "-b"]
    lane_ids = itertools.count(1)

    class Lane:
        def __init__(self, sid, dsid, dlast, pos_next, lid=0):
            self.id, self.session, self.dsession = lid, sid, dsid
            self.fed: dict[int, int] = {}
            self.pos_next, self.dlast = pos_next, dlast
            self.fork_pos = None              # spare only: the position it differs at

    main = Lane(session, dsession, dlogits if drafter is not None else None, n_prompt, 0)
    spare_lane = None
    held: list = []                           # spare results that beat the main verdict

    def kill(lane):
        state["live"].discard(lane.id)

    def renew(lane):                          # same session, new id: drops its in-flight items
        kill(lane)
        lane.id = next(lane_ids)
        state["live"].add(lane.id)
        # 11-25: words already inside a device chain can't be dropped by the host;
        # tell the chain's devices (ahead of their queues) to skip the dead ones
        for st in stages:
            if hasattr(st, "cancel"):
                st.cancel(session, sorted(state["live"]))

    def commit(tok: int) -> bool:
        tokens.append(tok)
        stats["committed"] += 1
        if on_token is not None:
            on_token(tok, stream.push(tok))
        return tok in eos or stats["committed"] >= max_tokens

    def embed(tok: int):
        with GPU_LOCK:
            return coord.embed[tok].reshape(1, -1).to(coord.dtype).float().cpu()

    def feed(lane, tok: int, truncate_to=None) -> None:
        item = {"epoch": lane.id, "pos": lane.pos_next, "x": embed(tok), "session": lane.session,
                "t_in": time.perf_counter(), "token": tok}
        if truncate_to is not None:
            item["truncate_to"] = truncate_to
        lane.fed[lane.pos_next] = tok
        lane.pos_next += 1
        stats["fed"] += 1
        head.in_q.put(item)

    def lookup_guess(lane) -> int | None:
        """Copy-guessing: last 3 words seen before -> the word that followed."""
        seq = tokens + [lane.fed[p] if p in lane.fed else main.fed[p]
                        for p in range(len(tokens), lane.pos_next)]
        if len(seq) < 4:
            return None
        key = seq[-3:]
        for i in range(len(seq) - 4, -1, -1):
            if seq[i:i + 3] == key:
                return seq[i + 3]
        return None

    import random as _random
    rng = _random.Random(1234)
    orng = _random.Random(4321)

    def draft_next(lane):
        """(guess, confidence, second choice) -- confidence/second None for copy-guesses."""
        guess = lookup_guess(lane) if lookup else None
        conf = alt = None
        if guess is not None:
            stats["lookup"] += 1
        elif lane.dlast is not None:
            pr = torch.softmax(lane.dlast.float(), -1)
            v, ix = torch.topk(pr, 2)
            guess, alt, conf = int(ix[0]), int(ix[1]), float(v[0])
            stats["model_draft"] += 1
        else:
            return None, None, None
        if draft_noise and rng.random() < draft_noise:   # testing: force misses
            guess = rng.randrange(1000, 20000)
        if oracle is not None:                           # testing: dial the hit rate
            i = lane.pos_next - n_prompt
            if 0 <= i < len(oracle):
                guess = int(oracle[i]) if orng.random() < oracle_hit else (int(oracle[i]) + 7) % 150000
                conf, alt = None, None
        return guess, conf, alt

    def advance_drafter(lane, tok: int, at: int) -> None:
        if drafter is not None:
            lane.dlast = drafter.feed(lane.dsession, at, [tok])

    def accept(logits, tok_fed: int) -> tuple[bool, int]:
        top = int(torch.argmax(logits).item())
        if tok_fed == top:
            return True, top
        if close_enough:
            probs = torch.softmax(logits.float(), dim=-1)
            vals, idx = torch.topk(probs, close_k)
            if tok_fed in idx.tolist() and probs[tok_fed] >= close_ratio * vals[0]:
                stats["close_enough"] += 1
                return True, tok_fed
        return False, top

    def open_spare(q: int, alt: int):
        """Fork at position q: spare = main's first q positions + `alt` at q."""
        nonlocal spare_lane
        other = 1 - sessions.index(main.session)
        sp = Lane(sessions[other], dsessions[other], None, q, next(lane_ids))
        state["live"].add(sp.id)
        sp.fork_pos = q
        head.in_q.put({"epoch": sp.id, "op": "fork", "src": main.session, "dst": sp.session,
                       "keep": q, "pos": -1})
        drafter.fork(main.dsession, sp.dsession, q)
        feed(sp, alt, truncate_to=q)
        advance_drafter(sp, alt, q)
        stats["forks"] += 1
        spare_lane = sp

    def drop_spare():
        nonlocal spare_lane
        if spare_lane is not None:
            kill(spare_lane)
            spare_lane = None
        held.clear()

    decode_t0 = time.perf_counter()
    busy0 = [w.busy_ms for w in workers]     # busy % counts the answer only
    done = commit(first)
    error = None
    try:
        if not done:
            feed(main, first)
            advance_drafter(main, first, n_prompt)
            while not done:
                # top up: keep `window` words in flight past the last verified one
                while main.pos_next - len(tokens) < window and main.pos_next < n_prompt + max_tokens:
                    guess, conf, alt = draft_next(main)
                    if guess is None:
                        break
                    q = main.pos_next
                    feed(main, guess)
                    advance_drafter(main, guess, q)
                    if (use_spare and spare_lane is None and conf is not None
                            and conf < fork_conf and alt != guess):
                        open_spare(q, alt)
                if spare_lane is not None:    # a few words after the 2nd choice
                    while (spare_lane.pos_next - spare_lane.fork_pos < spare_window
                           and spare_lane.pos_next < n_prompt + max_tokens):
                        guess, _, _ = draft_next(spare_lane)
                        if guess is None:
                            break
                        at = spare_lane.pos_next
                        feed(spare_lane, guess)
                        advance_drafter(spare_lane, guess, at)
                res = results.get(timeout=120)
                if res is _STOP:
                    break
                if res.get("op") == "fork":
                    continue
                if "error" in res:
                    if res["epoch"] in state["live"]:
                        raise RuntimeError(res["error"])
                    continue
                if res["epoch"] not in state["live"]:
                    stats["stale"] += 1
                    continue
                if spare_lane is not None and res["epoch"] == spare_lane.id:
                    held.append(res)          # judged once the main lane reaches it
                    continue
                pending = [res]
                while pending and not done:
                    res = pending.pop(0)
                    p = res["pos"]             # output of the word at p -> word p+1
                    logits = coord.logits(res["x"][-1])
                    if (p + 1) in main.fed:
                        ok, word = accept(logits, main.fed[p + 1])
                        if ok:
                            stats["accepted"] += 1
                            if spare_lane is not None and spare_lane.fork_pos == p + 1:
                                drop_spare()   # main guess was right: spare dropped, silent
                            done = commit(word)
                            continue
                        stats["miss"] += 1
                        sp = spare_lane
                        if sp is not None and sp.fork_pos == p + 1 and sp.fed.get(p + 1) == word:
                            # the 2nd choice was right: its lane becomes the main lane
                            stats["spare_hit"] += 1
                            kill(main)
                            main, spare_lane = sp, None
                            done = commit(word)
                            pending.extend(sorted(held, key=lambda r: r["pos"]))
                            held.clear()
                            continue
                        drop_spare()
                        renew(main)
                        for q in list(main.fed):
                            if q > p:
                                del main.fed[q]
                        main.pos_next = p + 1
                        done = commit(word)
                        if not done:
                            feed(main, word, truncate_to=p + 1)
                            advance_drafter(main, word, p + 1)
                    else:                      # nothing was in flight: plain step
                        stats["plain"] += 1
                        word = int(torch.argmax(logits).item())
                        done = commit(word)
                        if not done:
                            feed(main, word, truncate_to=p + 1)
                            advance_drafter(main, word, p + 1)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
    finally:
        state["epoch"] += 1                    # drop whatever is still in flight
        state["live"].clear()
        for w in workers:
            w.stop()
        for sid in sessions:
            try:
                pipeline.reset(sid)
            except Exception:  # noqa: BLE001
                pass
        if drafter is not None:
            for sid in dsessions:
                drafter.reset(sid)
    decode_ms = (time.perf_counter() - decode_t0) * 1000.0
    gen = tokens[n_prompt:]
    if gen and gen[-1] in eos:
        gen = gen[:-1]
    out = {
        "text": coord.tokenizer.decode(gen, skip_special_tokens=True),
        "tokens": tokens, "prompt_tokens": n_prompt, "generated": len(tokens) - n_prompt,
        "prefill_ms": round(prefill_ms, 1), "decode_ms": round(decode_ms, 1),
        "tok_per_s": round((len(tokens) - n_prompt) / (decode_ms / 1000.0), 2) if decode_ms else 0,
        "stats": dict(stats),
        "accept_rate": round(stats["accepted"] / max(1, stats["accepted"] + stats["miss"]), 3),
        "stages": [{"name": w.stage.name, "ran": w.ran, "skipped": w.skipped,
                    "busy_ms": round(w.busy_ms - b0, 1),
                    "busy_pct": round(100 * (w.busy_ms - b0) / decode_ms, 1) if decode_ms else 0}
                   for w, b0 in zip(workers, busy0)],
        "window": window, "lookup": lookup, "close_enough": close_enough, "wan_ms": wan_ms,
        "spare": use_spare, "spare_window": spare_window if use_spare else 0,
    }
    if error:
        out["error"] = error
    return out
