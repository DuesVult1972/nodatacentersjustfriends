"""Training-free ways to let devices work at the same time (emulator), 2026-11-18.

    PYTHONPATH=. .venv/bin/python scripts/parsim.py models/Qwen3-0.6B

(a) layer parallelism: neighbouring middle layers run side by side from the SAME
    input, outputs added: x <- x + d_l(x) + d_{l+1}(x)   (groups of g layers)
(b) device blocks side by side: two neighbouring blocks of k layers each run from
    the same input (two devices of a chain working at once), outputs added
(c) shard lag only in the middle layers (first/last `edge` layers exact)
Agreement = share of positions where the top word equals the exact model's
(teacher-forced on the exact model's greedy answers).
"""
from __future__ import annotations

import json
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts")
from lagsim import PROMPTS  # noqa: E402

TOKENS = 96


def main(model):
    from transformers import AutoTokenizer

    from mesh.qwen3 import apply_rope, load_blocks, load_config, load_edges, rms_norm, rope_tables
    cfg, _ = load_config(model)
    dt = torch.float32
    blocks = load_blocks(model, cfg, 0, cfg.layers, dtype=dt, device="cpu")
    embed, norm, head = load_edges(model, cfg, dtype=dt, device="cpu")
    tok = AutoTokenizer.from_pretrained(model)
    hd, G, KV, H = cfg.head_dim, cfg.group, cfg.kv_heads, cfg.heads
    L = cfg.layers

    def layer_delta(w, x, cos, sin, mask):
        n = x.shape[0]
        y = rms_norm(x, w["in_norm"], cfg.eps)
        q = (y @ w["q"]).reshape(n, H, hd)
        k = (y @ w["k"]).reshape(n, KV, hd)
        v = (y @ w["v"]).reshape(n, KV, hd)
        q = apply_rope(rms_norm(q, w["q_norm"], cfg.eps), cos, sin)
        k = apply_rope(rms_norm(k, w["k_norm"], cfg.eps), cos, sin)
        sc = torch.einsum("nkgd,tkd->nkgt", q.reshape(n, KV, G, hd), k) / math.sqrt(hd) + mask[:, None, None, :]
        att = torch.einsum("nkgt,tkd->nkgd", torch.softmax(sc, -1), v).reshape(n, H * hd)
        da = att @ w["o"]
        y = rms_norm(x + da, w["post_norm"], cfg.eps)
        return da + (F.silu(y @ w["gate"]) * (y @ w["up"])) @ w["down"]

    def forward(ids, groups):
        """groups: list of lists of layer indices; layers in one group share input."""
        n = len(ids)
        x = embed[torch.tensor(ids)].to(dt)
        cos, sin = rope_tables(hd, torch.arange(n), cfg.rope_theta, "cpu", dt)
        mask = torch.full((n, n), float("-inf")).triu(1)
        for g in groups:
            x = x + sum(layer_delta(blocks[l], x, cos, sin, mask) for l in g)
        return F.linear(rms_norm(x, norm, cfg.eps), head)

    def seq_groups():
        return [[l] for l in range(L)]

    def pair_groups(g, lo, hi):
        out = [[l] for l in range(lo)]
        l = lo
        while l < hi:
            out.append(list(range(l, min(l + g, hi))))
            l += g
        return out + [[l] for l in range(hi, L)]

    def block_groups(k, first_dev, devices=2):
        """Chain of blocks of k layers; `devices` neighbouring blocks from first_dev
        run side by side. Expressed per layer: layer j of each parallel block shares
        input with layer j of the others -- approximated as one sum of blocks from
        the same input (each block run sequentially inside itself)."""
        return k, first_dev, devices

    def forward_blocks(ids, k, first, devices):
        n = len(ids)
        x = embed[torch.tensor(ids)].to(dt)
        cos, sin = rope_tables(hd, torch.arange(n), cfg.rope_theta, "cpu", dt)
        mask = torch.full((n, n), float("-inf")).triu(1)
        starts = list(range(0, L, k))
        par = set(starts[first:first + devices])
        i = 0
        while i < len(starts):
            s = starts[i]
            if s in par:
                group = [st for st in starts[i:i + devices]]
                base = x
                total = 0
                for st in group:           # each block runs its own layers from `base`
                    xb = base
                    for l in range(st, min(st + k, L)):
                        xb = xb + layer_delta(blocks[l], xb, cos, sin, mask)
                    total = total + (xb - base)
                x = base + total
                i += len(group)
            else:
                for l in range(s, min(s + k, L)):
                    x = x + layer_delta(blocks[l], x, cos, sin, mask)
                i += 1
        return F.linear(rms_norm(x, norm, cfg.eps), head)

    with torch.no_grad():
        seqs = []
        for p in PROMPTS:
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                             add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
            seq = list(ids)
            for _ in range(TOKENS):
                nxt = int(forward(seq, seq_groups())[-1].argmax())
                seq.append(nxt)
                if nxt in tok.all_special_ids:
                    break
            seqs.append((len(ids), seq))

        def agree(fn):
            a = t = 0
            for n0, seq in seqs:
                ref = torch.tensor(seq[n0:])
                got = fn(seq)[n0 - 1:len(seq) - 1].argmax(-1)
                a += int((got == ref).sum())
                t += len(ref)
            return round(a / t, 3)

        res = {"exact": agree(lambda s: forward(s, seq_groups()))}
        print("exact", res["exact"], flush=True)
        mid = (4, L - 4)
        for g in (2, 3, 4):
            for lo, hi in (mid, (8, L - 8)):
                key = f"layers side-by-side x{g}, layers {lo}-{hi}"
                res[key] = agree(lambda s: forward(s, pair_groups(g, lo, hi)))
                print(key, res[key], flush=True)
        for k, first in ((7, 1), (4, 2), (4, 3), (2, 5)):
            key = f"two {k}-layer device blocks side by side (blocks {first},{first + 1})"
            res[key] = agree(lambda s: forward_blocks(s, k, first, 2))
            print(key, res[key], flush=True)
    print(json.dumps({"model": model, "agreement": res}))


if __name__ == "__main__":
    main(sys.argv[1])
