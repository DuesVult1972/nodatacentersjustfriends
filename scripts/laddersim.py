"""NINJAM without retraining, the consistent way ("Ladder Residual", 2025), 2026-11-19.

    PYTHONPATH=. .venv/bin/python scripts/laddersim.py models/Qwen3-0.6B [device]

lagsim.py let each device see its OWN slice on time and the others' late, so the
devices disagreed about the state -> 2-9% agreement. Here everyone sees the same,
slightly old state: a module (attention or MLP) starts from the residual stream
WITHOUT the last `lag` modules' outputs; those are added when they "arrive". With
data-centre-style splitting, the network exchange of a module then overlaps with
the next `lag` modules of compute instead of blocking them.

Variants: lag 1/2/4 modules, applied to the top half / top 3/4 / all layers.
Teacher-forced on the exact model's own greedy answers:
  agree   share of positions where the top word is unchanged
  logp    mean log-prob the lagged model gives the exact model's word (quality)
"""
from __future__ import annotations

import json
import sys

import torch
import torch.nn.functional as F

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Tell a short story about a lighthouse keeper and a storm.",
    "What are the main causes of inflation? Answer in a few sentences.",
]
TOKENS = 80


def main(model: str, dev: str = "cpu") -> None:
    import math

    from mesh.qwen3 import apply_rope, load_blocks, load_config, load_edges, rms_norm, rope_tables
    from transformers import AutoTokenizer

    cfg, _ = load_config(model)
    dt = torch.float32 if dev == "cpu" else torch.float16
    blocks = load_blocks(model, cfg, 0, cfg.layers, dtype=dt, device=dev)
    embed, norm, head = load_edges(model, cfg, dtype=dt, device=dev)
    tok = AutoTokenizer.from_pretrained(model)
    hd, G, KV = cfg.head_dim, cfg.group, cfg.kv_heads

    def attn(w, x, cos, sin, mask):
        n = x.shape[0]
        y = rms_norm(x, w["in_norm"], cfg.eps)
        q = (y @ w["q"]).reshape(n, KV * G, hd)
        k = (y @ w["k"]).reshape(n, KV, hd)
        v = (y @ w["v"]).reshape(n, KV, hd)
        q = apply_rope(rms_norm(q, w["q_norm"], cfg.eps), cos, sin)
        k = apply_rope(rms_norm(k, w["k_norm"], cfg.eps), cos, sin)
        sc = torch.einsum("nkgd,tkd->nkgt", q.reshape(n, KV, G, hd).float(), k.float()) / math.sqrt(hd)
        sc = sc + mask[:, None, None, :]
        a = torch.einsum("nkgt,tkd->nkgd", torch.softmax(sc, -1), v.float()).to(x.dtype)
        return a.reshape(n, -1) @ w["o"]

    def mlp(w, x):
        y = rms_norm(x, w["post_norm"], cfg.eps)
        return (F.silu(y @ w["gate"]) * (y @ w["up"])) @ w["down"]

    def forward(ids, lag=0, from_layer=None):
        n = len(ids)
        x = embed[torch.tensor(ids, device=dev)].to(dt)
        cos, sin = rope_tables(hd, torch.arange(n), cfg.rope_theta, dev, dt)
        mask = torch.full((n, n), float("-inf"), device=dev).triu(1)
        start = cfg.layers if from_layer is None else from_layer
        pend: list[torch.Tensor] = []          # outputs still "in the network"
        for l, w in enumerate(blocks):
            for kind in ("attn", "mlp"):
                laggy = lag > 0 and l >= start
                if not laggy:                  # land everything before an exact module
                    for d in pend:
                        x = x + d
                    pend = []
                out = attn(w, x, cos, sin, mask) if kind == "attn" else mlp(w, x)
                if laggy:
                    pend.append(out)
                    while len(pend) > lag:      # oldest has arrived
                        x = x + pend.pop(0)
                else:
                    x = x + out
        for d in pend:
            x = x + d
        return F.linear(rms_norm(x, norm, cfg.eps), head).float()

    seqs = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                             add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
            seq = list(ids)
            for _ in range(TOKENS):            # exact greedy (full recompute; short answers)
                nxt = int(forward(seq)[-1].argmax())
                seq.append(nxt)
                if nxt in tok.all_special_ids:
                    break
            seqs.append((len(ids), seq))
            print("exact:", repr(tok.decode(seq[len(ids):])[:60]), flush=True)
        L = cfg.layers
        res = {}
        variants = [(0, None)] + [(lag, L * f // 4) for lag in (1, 2, 4) for f in (2, 1, 0)]
        for lag, frm in variants:
            agree = total = 0
            lp = 0.0
            sample = None
            for n0, seq in seqs:
                lg = forward(seq, lag, frm)[n0 - 1:len(seq) - 1]
                ref = torch.tensor(seq[n0:], device=lg.device)
                agree += int((lg.argmax(-1) == ref).sum())
                total += len(ref)
                lp += float(torch.log_softmax(lg, -1).gather(1, ref[:, None]).sum())
            if lag and frm == L // 2:          # what the converted model writes on its own
                n0, seq = seqs[0]
                s = seq[:n0]
                for _ in range(40):
                    s.append(int(forward(s, lag, frm)[-1].argmax()))
                sample = tok.decode(s[n0:])[:120]
            key = "exact" if not lag else f"lag {lag} module(s), layers {frm}-{L}"
            res[key] = {"agree": round(agree / total, 3), "logp": round(lp / total, 3)}
            if sample:
                res[key]["writes"] = sample
            print(key, json.dumps(res[key]), flush=True)
    json.dump(res, open(f"logs/laddersim_{model.rstrip('/').split('/')[-1]}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu")
