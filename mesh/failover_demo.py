"""Worker failover demonstration: kill a device mid-generation.

Requires a replica holding the same layer range. The coordinator promotes the
replica, rebuilds the KV state from the token prefix, and continues. With greedy
sampling the recovered output must remain identical to the uninterrupted run.
"""
from __future__ import annotations

import json
import sys

import torch

from .cli import WorkerProcess, environment, make_pipeline
from .coordinator import Coordinator, plan_layers
from .qwen3 import load_config


def cmd_failover(args) -> int:
    cfg, _ = load_config(args.model)
    names = args.roles.split(",")
    ranges = plan_layers(cfg, [float(w) for w in args.weights.split(",")])
    splits = {name: ranges[i] for i, name in enumerate(names)}

    victim = args.victim or names[1]
    if victim not in splits:
        raise SystemExit(f"victim {victim!r} is not one of {names}")
    standby = {victim + "-replica": splits[victim]}

    _, pipeline, processes = make_pipeline(
        args.model, splits, local=names[0], device_local=args.local_device,
        device_remote=args.remote_device, dtype=args.dtype, standby=standby)
    victim_proc = next(p for p in processes if p.name == victim)
    replica_proc = next(p for p in processes if p.name == victim + "-replica")

    killed = {"at": None}

    def on_token(index, token, text):
        if killed["at"] is None and index == args.kill_after:
            victim_proc.kill()
            killed["at"] = index
            print(f"\n[killed {victim} after {index} tokens]\n", flush=True)

    try:
        coordinator = Coordinator(args.model, pipeline, device=args.coordinator_device,
                                  dtype=getattr(torch, args.dtype))
        ids = coordinator.chat_ids(args.prompt)
        counter = {"n": 0}

        def callback(token, text):
            counter["n"] += 1
            on_token(counter["n"], token, text)
            if not args.quiet:
                print(text, end="", flush=True)

        result = coordinator.generate_ids(ids, max_tokens=args.max_tokens,
                                          temperature=0.0, on_token=callback)
        if not args.quiet:
            print(flush=True)

        # Independent greedy reference for the same prompt.
        if args.check_reference:
            from .reference import Reference

            reference = Reference(args.model, dtype=torch.float32)
            expected = reference.greedy(ids, steps=args.max_tokens)[:args.max_tokens]
            actual = result.tokens[len(ids):]
            limit = min(len(expected), len(actual))
            match = expected[:limit] == actual[:limit]
        else:
            expected, match = [], None

        plan = pipeline.plan()
        verdict = {
            "killed_worker": victim,
            "killed_after_tokens": killed["at"],
            "recovered": result.recovered,
            "tokens": result.tokens[len(ids):],
            "text": result.text,
            "reference_tokens": expected,
            "tokens_match_reference": match,
            "standby_used": any(item["name"].endswith("-replica") for item in plan),
            "plan": plan,
            "stats": result.worker_stats,
            "prefill_ms": round(result.prefill_ms, 3),
            "decode_ms": round(result.decode_ms, 3),
            "environment": environment(),
        }
        print(json.dumps(verdict, indent=2))
        if args.evidence:
            from pathlib import Path

            Path(args.evidence).parent.mkdir(parents=True, exist_ok=True)
            Path(args.evidence).write_text(json.dumps(verdict, indent=2))
        ok = bool(result.recovered) and (match is not False)
        return 0 if ok else 3
    finally:
        for proc in processes:
            proc.stop()
        pipeline.close()


if __name__ == "__main__":
    sys.exit(2)
