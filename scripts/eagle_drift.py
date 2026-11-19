"""Is the EAGLE miss caused by our double quantization? (Mac only, 2026-11-19)

    PYTHONPATH=. .venv/bin/python scripts/eagle_drift.py models/Qwen3-14B-AWQ head_dir [head_dir2]

1. our Q4 14B (as the mesh runs it) writes 4 answers and gives its taps
2. the same text through the official AWQ weights dequantized to fp16 (quantized
   once, like what the head was trained near), one layer at a time
3. every EAGLE head scores both tap sets on the same text. Saves the taps to
   logs/eagle_taps.pt so a correction can be fitted without rerunning the 14B.
"""
from __future__ import annotations

import gc
import json
import sys
import time

import torch

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Tell a short story about a lighthouse keeper and a storm.",
    "What are the main causes of inflation? Answer in a few sentences.",
    "Write a polite email asking a landlord to fix a leaking sink.",
    "Give step by step instructions to change a flat bicycle tyre.",
]
TOKENS = 96
MAXRUN = 8


def score(eg, embed, seqs, taps, cuts):
    s1 = n1 = 0
    runs = []
    for (n0, seq), t in zip(seqs, taps):
        dev = eg.device
        hid = eg.fuse(*(t[c].to(dev) for c in cuts))
        emb = embed.index_select(0, torch.tensor(seq[1:], device=dev))
        eg.reset("e")
        hout, lg = eg.layer("e", 0, emb, hid[:-1])
        pred = eg.to_target(lg.argmax(-1)).tolist()
        bk, bv = eg.kv["e"]
        for i in range(n0 - 2, len(seq) - 2):
            s1 += pred[i] == seq[i + 2]
            n1 += 1
            eg.kv["r"] = (bk[:i + 1], bv[:i + 1])
            chain = eg.draft("r", i, hout[i], pred[i], embed, min(MAXRUN, len(seq) - 2 - i))
            acc = 0
            for j, tk in enumerate(chain):
                if tk != seq[i + 2 + j]:
                    break
                acc += 1
            runs.append(acc)
    return {"step1_exact": round(s1 / n1, 3), "mean_accepted": round(sum(runs) / len(runs), 2)}


def main(big: str, heads: list[str]) -> None:
    from mesh import host as H
    from mesh.coordinator import Coordinator
    from mesh.eagle import Eagle3, tap_layers
    from mesh.gpucheck import dequantized_blocks
    from mesh.qwen3 import BlockRunner, load_blocks, load_config

    dev = "mps"
    cfg, _ = load_config(big)
    cuts = list(tap_layers(cfg.layers))
    H.MAC_WEIGHTS["format"] = "q4"
    t0 = time.time()
    blocks = dequantized_blocks(big, 0, cfg.layers, dtype=torch.float16, device=dev, q4mac=True)
    full = BlockRunner(cfg, blocks, 0, device=dev, dtype=torch.float16)
    coord = Coordinator(big, H.HostPipeline([H.LocalStage(full, (0, cfg.layers))], cfg),
                        device=dev, dtype=torch.float32)
    print(f"Q4 14B loaded {time.time() - t0:.0f} s", flush=True)
    seqs, q4taps = [], []
    with torch.no_grad():
        for p in PROMPTS:
            ids = coord.chat_ids(p)
            res = coord.generate_ids(ids, max_tokens=TOKENS, temperature=0.0)
            seqs.append((len(ids), res.tokens))
        for n0, seq in seqs:
            x = coord.embed.index_select(0, torch.tensor(seq, device=dev)).to(torch.float16)
            t = {}
            bounds = [0] + cuts + [cfg.layers]
            for a, b in zip(bounds[:-1], bounds[1:]):
                if a in cuts:
                    t[a] = x.float().cpu()
                r = BlockRunner(cfg, blocks[a:b], a, device=dev, dtype=torch.float16)
                x = r.forward("tf", 0, x)
                del r
            q4taps.append(t)
    embed_cpu = coord.embed.float().cpu()
    del coord, full, blocks
    gc.collect()
    torch.mps.empty_cache()
    print("Q4 answers + taps done", flush=True)

    # ---- the same text through AWQ (quantized once), layer by layer, fp16
    t0 = time.time()
    xs = [embed_cpu.index_select(0, torch.tensor(seq)).to(dev, torch.float16) for _, seq in seqs]
    awqtaps = [{} for _ in seqs]
    with torch.no_grad():
        for layer in range(cfg.layers):
            blk = load_blocks(big, cfg, layer, layer + 1, dtype=torch.float16, device=dev)
            r = BlockRunner(cfg, blk, layer, device=dev, dtype=torch.float16)
            for i in range(len(xs)):
                if layer in cuts:
                    awqtaps[i][layer] = xs[i].float().cpu()
                xs[i] = r.forward(f"s{i}", 0, xs[i])
            del r, blk
            torch.mps.empty_cache()
            if layer % 10 == 9:
                print(f"  AWQ layer {layer + 1}/{cfg.layers} ({time.time() - t0:.0f} s)", flush=True)
    for c in cuts:
        cos = torch.nn.functional.cosine_similarity(
            torch.cat([q[c] for q in q4taps]), torch.cat([a[c] for a in awqtaps]), dim=-1)
        print(f"tap {c}: Q4 vs AWQ cosine mean {cos.mean():.4f} min {cos.min():.4f}", flush=True)
    torch.save({"seqs": seqs, "cuts": cuts, "q4": q4taps, "awq": awqtaps}, "logs/eagle_taps.pt")
    del xs
    torch.mps.empty_cache()

    out = {}
    embed = embed_cpu.to(dev, torch.float16)
    with torch.no_grad():
        for hd in heads:
            eg = Eagle3(hd, dev)
            out[hd] = {"q4_taps": score(eg, embed, seqs, q4taps, cuts),
                       "awq_taps": score(eg, embed, seqs, awqtaps, cuts)}
            print(hd, json.dumps(out[hd]), flush=True)
            del eg
            torch.mps.empty_cache()
    with open("logs/eagle_drift.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
