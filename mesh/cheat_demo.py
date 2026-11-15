"""Cheating-peer detection demonstration.

One worker is started with `--corrupt 0.05` so every activation it returns is 5%
wrong. A replica holds the same layer range. With shadow verification enabled the
coordinator executes each token on both peers, compares the activations, quarantines
the liar and continues on the honest replica — and the final text still matches the
single-device reference.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .cli import environment, make_pipeline
from .coordinator import Coordinator, plan_layers
from .qwen3 import load_config


def cmd_cheat(args) -> int:
    cfg, _ = load_config(args.model)
    names = args.roles.split(",")
    ranges = plan_layers(cfg, [float(w) for w in args.weights.split(",")])
    splits = {name: ranges[i] for i, name in enumerate(names)}
    victim = args.victim or names[1]
    standby = {victim + "-replica": splits[victim]}

    _, pipeline, processes = make_pipeline(
        str(args.model), splits, local=names[0], device_local=args.local_device,
        device_remote=args.remote_device, dtype=args.dtype, standby=standby,
        corrupt={victim: args.corrupt})
    try:
        coordinator = Coordinator(args.model, pipeline, device=args.coordinator_device,
                                  dtype=getattr(torch, args.dtype))
        ids = coordinator.chat_ids(args.prompt)
        if not args.quiet:
            print(f"\n[victim {victim} returns activations scaled by 1+{args.corrupt}]",
                  flush=True)
        result = coordinator.generate_ids(
            ids, max_tokens=args.max_tokens, temperature=0.0,
            verify_every=1,
            on_token=None if args.quiet else (lambda t, text: print(text, end="", flush=True)))
        if not args.quiet:
            print(flush=True)

        reference = None
        if args.check_reference:
            from .reference import Reference

            reference = Reference(args.model, dtype=torch.float32)
            expected = reference.greedy(ids, steps=args.max_tokens)[:args.max_tokens]
            actual = result.tokens[len(ids):]
            limit = min(len(expected), len(actual))
            match = expected[:limit] == actual[:limit]
        else:
            expected, match = [], None

        stats = {stage["name"]: {
            "verified_tokens": stage.get("verified_tokens", 0),
            "verify_max_rel_diff": stage.get("verify_max_rel_diff", 0.0),
            "mismatches": stage.get("mismatches", 0),
            "recoveries": stage.get("recoveries", 0),
        } for stage in result.worker_stats}

        verdict = {
            "victim": victim,
            "corruption": args.corrupt,
            "recovered": result.recovered,
            "text": result.text,
            "tokens": result.tokens[len(ids):],
            "reference_tokens": expected,
            "tokens_match_reference": match,
            "verification": stats,
            "plan": pipeline.plan(),
            "environment": environment(),
        }
        print(json.dumps(verdict, indent=2))
        if args.evidence:
            Path(args.evidence).parent.mkdir(parents=True, exist_ok=True)
            Path(args.evidence).write_text(json.dumps(verdict, indent=2))
        caught = any("quarantined" in item for item in result.recovered)
        return 0 if caught and match is not False else 3
    finally:
        for proc in processes:
            proc.stop()
        pipeline.close()
