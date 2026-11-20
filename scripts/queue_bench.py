"""Queued execution benchmark on a REAL checkpoint (2026-11-20).

    PYTHONPATH=. .venv/bin/python scripts/queue_bench.py models/Qwen3-1.7B [--conc 1,2,4,8,16] [--tokens 100]

Mac-local (every layer in one BlockRunner, the host's own loader). For each
concurrency n: n independent prompts arrive together, at most n in the batch,
greedy decoding, fixed output length. Measures aggregate committed tok/s,
p50/p95 request latency and time-to-first-token, prefill and decode separately,
and checks every request's tokens against the production single-request path
(Coordinator.generate_ids). Writes logs/queue_bench_<model>_<stamp>.jsonl
(one line per request + one summary line per n) and prints a table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Write a short story about a lighthouse keeper and a storm.",
    "What are the main causes of inflation? Explain in detail.",
    "Describe the water cycle for a ten-year-old.",
    "Write a polite email asking a landlord to fix a leaking sink.",
    "Summarise the plot of Romeo and Juliet.",
    "Give step by step instructions to change a flat bicycle tyre.",
    "Explain the difference between TCP and UDP.",
    "Write a product description for a reusable water bottle.",
    "What should a beginner know before running a marathon?",
    "Explain photosynthesis in simple terms.",
    "Write a haiku sequence about autumn, then explain each one.",
    "How does a bill become a law in the United States?",
    "Describe how to make a basic tomato sauce from scratch.",
    "Explain what a neural network is to a high school student.",
    "List the planets of the solar system with one fact about each.",
]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def fingerprint(model: str) -> str:
    h = hashlib.sha256()
    root = Path(model)
    for f in ("config.json", "model.safetensors.index.json"):
        if (root / f).exists():
            h.update((root / f).read_bytes())
    for f in sorted(root.glob("*.safetensors")):
        h.update(f"{f.name}:{f.stat().st_size}".encode())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--conc", default="1,2,4,8,16")
    ap.add_argument("--tokens", type=int, default=100)
    args = ap.parse_args()
    conc = [int(c) for c in args.conc.split(",")]

    from mesh import host as H
    from mesh.batched import Request, run_queue
    from mesh.coordinator import Coordinator
    from mesh.qwen3 import load_config

    cfg, _ = load_config(args.model)
    t0 = time.time()
    stage = H.build_local_stage(args.model, cfg, 0)
    runner = stage.runner
    runner.max_sessions = max(conc) + 2
    coord = Coordinator(args.model, H.HostPipeline([stage], cfg),
                        device=str(runner.device), dtype=torch.float32)
    load_s = time.time() - t0
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    meta = {"model": args.model, "fingerprint": fingerprint(args.model), "commit": commit,
            "device": str(runner.device), "dtype": str(runner.dtype), "tokens": args.tokens,
            "kind": "MEASURED, Mac-local (MacBook Air M3 16 GB), real checkpoint, greedy"}
    stamp = time.strftime("%Y%m%d_%H%M")
    out = Path(f"logs/queue_bench_{Path(args.model).name}_{stamp}.jsonl")
    out.parent.mkdir(exist_ok=True)
    fh = out.open("w")
    fh.write(json.dumps({"event": "meta", **meta, "load_s": round(load_s, 1)}) + "\n")
    print(json.dumps(meta), flush=True)

    ids = [coord.chat_ids(p) for p in PROMPTS]
    # ---- production single-request path: reference tokens + speed ----------
    ref, base_tps = {}, []
    coord.generate_ids(ids[0], max_tokens=8)                 # warm-up
    for i in range(max(conc)):
        t = time.perf_counter()
        res = coord.generate_ids(ids[i], max_tokens=args.tokens, temperature=0.0)
        dt = time.perf_counter() - t
        ref[i] = res.tokens[len(ids[i]):]
        base_tps.append(len(ref[i]) / dt)
    base = round(statistics.median(base_tps), 2)
    print(f"production single request: {base} tok/s (median of {len(base_tps)})", flush=True)
    fh.write(json.dumps({"event": "baseline", "path": "Coordinator.generate_ids",
                         "tok_s_median": base, "tok_s": [round(x, 2) for x in base_tps]}) + "\n")

    rows = []
    for n in conc:
        reqs = [Request(rid=f"n{n}-r{i}", ids=ids[i], max_tokens=args.tokens) for i in range(n)]
        summ = run_queue(coord, runner, reqs, max_batch=n)
        tokens = sum(len(r.out) for r in reqs)
        decode_ms = sum(ms for _, ms in summ["step_ms"])
        lat = [r.t_done - r.arrive_s for r in reqs]
        ttft = [r.t_first - r.arrive_s for r in reqs]
        match, prefix = 0, []
        for i, r in enumerate(reqs):
            want = ref[i]
            k = 0
            while k < min(len(want), len(r.out)) and want[k] == r.out[k]:
                k += 1
            same = k == len(want)             # equal up to where the reference stopped
            match += same
            prefix.append(k)
            fh.write(json.dumps({"event": "request", "n": n, "rid": r.rid, "prompt": i,
                                 "prompt_tokens": len(r.ids), "out_tokens": len(r.out),
                                 "ttft_s": round(ttft[i], 3), "latency_s": round(lat[i], 3),
                                 "prefill_ms": round(r.prefill_ms, 1),
                                 "matches_single_request": same, "same_prefix": k,
                                 "ref_len": len(want), "token_ids": r.out}) + "\n")
        row = {"n": n, "agg_tok_s": round(tokens / summ["wall_s"], 2),
               "decode_tok_s": round((tokens - n) / (decode_ms / 1000), 2) if decode_ms else 0,
               "step_ms_mean": round(decode_ms / max(1, summ["steps"]), 1),
               "p50_latency_s": round(pct(lat, 50), 2), "p95_latency_s": round(pct(lat, 95), 2),
               "p50_ttft_s": round(pct(ttft, 50), 2), "p95_ttft_s": round(pct(ttft, 95), 2),
               "prefill_s": round(summ["prefill_ms"] / 1000, 2), "wall_s": round(summ["wall_s"], 2),
               "exact_match": f"{match}/{n}", "min_same_prefix": min(prefix),
               "vs_single_request_x": round(tokens / summ["wall_s"] / base, 2)}
        rows.append(row)
        fh.write(json.dumps({"event": "summary", **row}) + "\n")
        fh.flush()
        print(json.dumps(row), flush=True)
    fh.close()
    print("\n n | agg tok/s | x single | step ms | p50/p95 latency s | p50/p95 TTFT s | exact")
    for r in rows:
        print(f"{r['n']:>2} | {r['agg_tok_s']:>9} | {r['vs_single_request_x']:>8} | {r['step_ms_mean']:>7} |"
              f" {r['p50_latency_s']}/{r['p95_latency_s']} | {r['p50_ttft_s']}/{r['p95_ttft_s']} | {r['exact_match']}")
    print("trace:", out)


if __name__ == "__main__":
    main()
