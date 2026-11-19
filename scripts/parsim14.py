"""Whole-layer side-by-side on a big model (MPS, 4-bit), 2026-11-19 overnight.

    PYTHONPATH=. .venv/bin/python scripts/parsim14.py models/Qwen3-14B-AWQ

For each layout: (1) agreement with the exact model's words (teacher-forced on
the exact answers), (2) QUALITY: the layout writes its own answers greedily and
the exact model scores them (mean log-likelihood per word); compared with the
exact model's own answers. Similar score = different but equally good text.
"""
from __future__ import annotations

import json
import sys
import time

import torch
import torch.nn.functional as F

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Tell a short story about a lighthouse keeper and a storm.",
    "What are the main causes of inflation? Answer in a few sentences.",
]
TOKENS = 64


def main(model):
    from transformers import AutoTokenizer

    from mesh import host as H
    from mesh.gpucheck import dequantized_blocks
    from mesh.qwen3 import BlockRunner, load_config, load_edges, rms_norm

    cfg, _ = load_config(model)
    dev, dt = "mps", torch.float16
    H.MAC_WEIGHTS["format"] = "q4"
    blocks = dequantized_blocks(model, 0, cfg.layers, dtype=dt, device=dev, q4mac=True)
    embed, norm, head = load_edges(model, cfg, dtype=torch.bfloat16, device=dev)
    runners = [BlockRunner(cfg, [b], l, device=dev, dtype=dt, max_sessions=2) for l, b in enumerate(blocks)]
    tok = AutoTokenizer.from_pretrained(model)
    L = cfg.layers

    def logits_of(x):
        y = rms_norm(x.float(), norm.float(), cfg.eps)
        out = []
        for b in range(0, head.shape[0], 16384):
            out.append(F.linear(y, head[b:b + 16384].float()))
        return torch.cat(out, -1)

    def run(ids, groups):
        """groups: list of lists of BLOCKS (each block = list of layers); blocks in a
        group start from the same input, outputs added."""
        x = embed[torch.tensor(ids, device=dev)].to(dt)
        for group in groups:
            base = x
            total = None
            for blk in group:
                xb = base
                for l in blk:
                    runners[l].reset("s")
                    xb = runners[l].forward("s", 0, xb)
                    runners[l].reset("s")
                d = xb - base
                total = d if total is None else total + d
            x = base + total
        return logits_of(x)

    def chain(k):
        return [list(range(s, min(s + k, L))) for s in range(0, L, k)]

    def layouts():
        seq = [[b] for b in chain(1)]
        yield "exact", seq
        b4 = chain(4)                               # 10 blocks of 4 layers (like 10 devices)
        for i in (2, 4, 6):
            g = [[b] for b in b4[:i]] + [[b4[i], b4[i + 1]]] + [[b] for b in b4[i + 2:]]
            yield f"two 4-layer blocks side by side (blocks {i},{i + 1})", g
        g = [[b4[0]], [b4[1]]] + [[b4[i], b4[i + 1]] for i in range(2, 8, 2)] + [[b4[8]], [b4[9]]]
        yield "three pairs of 4-layer blocks side by side (chain 10 -> 7 steps)", g
        b8 = chain(8)
        yield "two 8-layer blocks side by side (blocks 2,3)", [[b8[0]], [b8[1]], [b8[2], b8[3]], [b8[4]]]

    def score(ids, n0):
        """mean log-prob per generated word under the exact model"""
        lg = run(ids, [[b] for b in chain(1)])[n0 - 1:len(ids) - 1]
        lp = torch.log_softmax(lg.float(), -1)
        tgt = torch.tensor(ids[n0:], device=dev)
        return float(lp.gather(1, tgt[:, None]).mean())

    out = {}
    with torch.no_grad():
        starts = []
        for p in PROMPTS:
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                             add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
            starts.append(ids)
        exact_seqs = None
        for name, groups in layouts():
            t0 = time.time()
            seqs = []
            for ids in starts:                      # the layout writes its own answer
                seq = list(ids)
                for _ in range(TOKENS):
                    nxt = int(run(seq, groups)[-1].argmax())
                    seq.append(nxt)
                    if nxt in tok.all_special_ids:
                        break
                seqs.append(seq)
            if exact_seqs is None:
                exact_seqs = seqs
            agree = total = 0
            for ids, es in zip(starts, exact_seqs):
                got = run(es, groups)[len(ids) - 1:len(es) - 1].argmax(-1).cpu()
                ref = torch.tensor(es[len(ids):])
                agree += int((got == ref).sum())
                total += len(ref)
            quality = sum(score(s, len(i)) for s, i in zip(seqs, starts)) / len(seqs)
            out[name] = {"agreement": round(agree / total, 3), "quality_logprob": round(quality, 3),
                         "sample": tok.decode(seqs[1][len(starts[1]):])[:160]}
            print(json.dumps({name: out[name]}), f"({time.time() - t0:.0f} s)", flush=True)
    print(json.dumps({"model": model, "results": out}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
