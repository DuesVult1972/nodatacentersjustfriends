"""Lag-tolerant splitting ("NINJAM inference") emulator, 2026-11-18.

Question: if N devices each hold a slice of EVERY layer (their own attention
heads + their own slice of the MLP, like data-centre tensor parallelism) and
nobody waits for the network -- each device uses the other devices' results
only once they are `lag` layers old -- how often does the model still pick the
exact model's next word?

    PYTHONPATH=. .venv/bin/python scripts/lagsim.py models/Qwen3-0.6B [devices]

Device i at layer l sees
    x_i(l) = x0 + sum_{j < l-lag} (everyone's delta_j) + sum_{l-lag <= j < l} own delta_j  [+ fill]
and computes its own attention-head slice and MLP slice from it. All deltas are
summed for the final answer (they all arrive eventually). lag 0 = exact.
fill modes for the missing recent deltas of the other devices:
    drop   leave them out
    prev   use those devices' deltas for the same layer from the PREVIOUS word
    scale  stand in own delta x (N-1) (assume the others did something similar)
Evaluation is teacher-forced on the exact model's own greedy answers: agreement
= share of positions where the lagged model's top word equals the exact one.
"""
from __future__ import annotations

import json
import math
import sys

import torch
import torch.nn.functional as F

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Tell a short story about a lighthouse keeper and a storm.",
    "List ten countries in Europe and their capitals.",
    "What are the main causes of inflation? Answer in a few sentences.",
    "Give step by step instructions to change a flat bicycle tyre.",
]
TOKENS = 96


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, cos, sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def main(model: str, n_dev: int = 4) -> None:
    from mesh.qwen3 import apply_rope, load_blocks, load_config, load_edges, rms_norm, rope_tables

    cfg, _ = load_config(model)
    dev, dt = "cpu", torch.float32
    blocks = load_blocks(model, cfg, 0, cfg.layers, dtype=dt, device=dev)
    embed, norm, head = load_edges(model, cfg, dtype=dt, device=dev)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    hd, G, KV = cfg.head_dim, cfg.group, cfg.kv_heads
    assert KV % n_dev == 0 and cfg.intermediate % n_dev == 0
    kv_per = KV // n_dev
    inter_per = cfg.intermediate // n_dev

    def shard(i):
        kvs = list(range(i * kv_per, (i + 1) * kv_per))
        qh = [g * G + j for g in kvs for j in range(G)]
        qc = torch.tensor([h * hd + d for h in qh for d in range(hd)])
        kc = torch.tensor([g * hd + d for g in kvs for d in range(hd)])
        ic = torch.arange(i * inter_per, (i + 1) * inter_per)
        return qc, kc, ic, len(qh)
    shards = [shard(i) for i in range(n_dev)]

    def forward(ids, lag, fill="drop"):
        """Teacher-forced pass over ids; returns logits [n, vocab]."""
        n = len(ids)
        x0 = embed[torch.tensor(ids)].to(dt)
        cos, sin = rope_tables(hd, torch.arange(n), cfg.rope_theta, dev, dt)
        mask = torch.full((n, n), float("-inf")).triu(1)
        deltas = []                                  # deltas[l][i] = [n, hidden]
        for l, w in enumerate(blocks):
            outs = []
            for i, (qc, kc, ic, nq) in enumerate(shards):
                x = x0.clone()
                for j in range(l):
                    if j < l - lag:
                        x = x + sum(deltas[j])
                    else:
                        x = x + deltas[j][i]
                        others = [deltas[j][k] for k in range(n_dev) if k != i]
                        if fill == "prev":
                            for o in others:
                                x = x + torch.cat([torch.zeros_like(o[:1]), o[:-1]], 0)
                        elif fill == "scale":
                            x = x + deltas[j][i] * (n_dev - 1)
                # attention slice (own heads)
                y = rms_norm(x, w["in_norm"], cfg.eps)
                q = (y @ w["q"][:, qc]).reshape(n, nq, hd)
                k = (y @ w["k"][:, kc]).reshape(n, kv_per, hd)
                v = (y @ w["v"][:, kc]).reshape(n, kv_per, hd)
                q = apply_rope(rms_norm(q, w["q_norm"], cfg.eps), cos, sin)
                k = apply_rope(rms_norm(k, w["k_norm"], cfg.eps), cos, sin)
                qg = q.reshape(n, kv_per, G, hd)
                sc = torch.einsum("nkgd,tkd->nkgt", qg, k) / math.sqrt(hd) + mask[:, None, None, :]
                att = torch.einsum("nkgt,tkd->nkgd", torch.softmax(sc, -1), v).reshape(n, nq * hd)
                da = att @ w["o"][qc, :]
                outs.append([da, None, x])
            # MLP slice: exact (lag 0) sees everyone's attention of this layer
            for i, (qc, kc, ic, nq) in enumerate(shards):
                da, _, x = outs[i]
                xa = x + (sum(o[0] for o in outs) if lag == 0 else da)
                y = rms_norm(xa, w["post_norm"], cfg.eps)
                dm = (F.silu(y @ w["gate"][:, ic]) * (y @ w["up"][:, ic])) @ w["down"][ic, :]
                outs[i][1] = dm
            deltas.append([o[0] + o[1] for o in outs])
        xL = x0 + sum(sum(d) for d in deltas)
        return F.linear(rms_norm(xL, norm, cfg.eps), head)

    @torch.no_grad()
    def greedy(ids, steps):
        seq = list(ids)
        for _ in range(steps):
            nxt = int(forward(seq, 0)[-1].argmax())
            seq.append(nxt)
            if nxt in tok.all_special_ids:
                break
        return seq

    results = {}
    with torch.no_grad():
        from mesh.qwen3 import BlockRunner
        probe = tok.encode("The quick brown fox jumps over the lazy dog because", add_special_tokens=False)
        r = BlockRunner(cfg, blocks, 0, device=dev, dtype=dt)
        ref_logits = F.linear(rms_norm(r.forward("s", 0, embed[torch.tensor(probe)].to(dt)), norm, cfg.eps), head)
        mine = forward(probe, 0)
        print("sanity: lag-0 emulator vs real model max diff",
              float((mine - ref_logits).abs().max()), "same argmax",
              bool((mine.argmax(-1) == ref_logits.argmax(-1)).all()), flush=True)
        seqs = []
        for p in PROMPTS:
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                             add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
            seqs.append((len(ids), greedy(ids, TOKENS)))
            print("exact answer:", repr(tok.decode(seqs[-1][1][len(ids):])[:70]), flush=True)
        for lag, fill in [(0, "drop"), (1, "drop"), (1, "prev"), (1, "scale"), (2, "drop"),
                          (2, "prev"), (4, "drop"), (4, "prev"), (8, "prev")]:
            agree = total = 0
            for n0, seq in seqs:
                ref = torch.tensor(seq[n0:])
                got = forward(seq, lag, fill)[n0 - 1:len(seq) - 1].argmax(-1)
                agree += int((got == ref).sum())
                total += len(ref)
            results[f"lag{lag}-{fill}"] = round(agree / total, 3)
            print(f"lag {lag} layers, fill={fill}: agreement {agree / total:.3f}", flush=True)
    print(json.dumps({"model": model, "devices": n_dev, "agreement": results}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
