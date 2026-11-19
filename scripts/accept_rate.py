"""How often does the small drafter guess the big model's next word? (Mac only)

    PYTHONPATH=. .venv/bin/python scripts/accept_rate.py models/Qwen3-14B-AWQ models/Qwen3-0.6B

The big model writes each answer greedily; then both models read the finished
text in one pass and we compare, position by position:
  exact      drafter's top word == big model's word        (assembly line, exact)
  top2/top4  big model's word is in the drafter's top 2/4  (what backup guesses buy)
  lookup     copy-guess (last 3 words seen before) fires / is right
  close      big model ranks the drafter's word top-3 with p >= 0.5 x best (lossy mode)
Then turns them into expected speed with the streaming formula
  tok/s = (1/(1-a)) / (L + a/(1-a) * B)
for the measured home chain (L 392 ms, B 203 ms) and for faster/longer chains.
"""
from __future__ import annotations

import json
import sys
import time

import torch

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Write a Python function that checks whether a string is a palindrome, with a docstring.",
    "Tell a short story about a lighthouse keeper and a storm.",
    "List ten countries in Europe and their capitals.",
    "What are the main causes of inflation? Answer in a few sentences.",
    "Write a polite email asking a landlord to fix a leaking sink.",
    "Summarise the plot of Romeo and Juliet in five sentences.",
    "Give step by step instructions to change a flat bicycle tyre.",
]
TOKENS = 128


def main(big: str, small: str) -> None:
    import gc

    from mesh import host as H
    from mesh.coordinator import Coordinator
    from mesh.gpucheck import dequantized_blocks
    from mesh.qwen3 import GPU_LOCK, BlockRunner, load_config
    from mesh.stream import Drafter

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    # ---- phase 1: the big model alone writes the answers ------------------
    cfg, _ = load_config(big)
    H.MAC_WEIGHTS["format"] = "q4"
    t0 = time.time()
    blocks = dequantized_blocks(big, 0, cfg.layers, dtype=torch.float16, device=dev, q4mac=True)
    runner = BlockRunner(cfg, blocks, 0, device=dev, dtype=torch.float16)
    del blocks
    coord = Coordinator(big, H.HostPipeline([H.LocalStage(runner, (0, cfg.layers))], cfg),
                        device=dev, dtype=torch.float32)
    print(f"big model loaded in {time.time() - t0:.0f} s", flush=True)
    answers = []
    for prompt in PROMPTS:
        ids = coord.chat_ids(prompt)
        t1 = time.time()
        res = coord.generate_ids(ids, max_tokens=TOKENS, temperature=0.0)
        gen_s = time.time() - t1
        seq = res.tokens
        n0 = len(ids)
        with torch.no_grad():
            hid = coord.pipeline.forward("acc", 0, coord.embed.index_select(
                0, torch.tensor(seq, device=dev)).to(coord.dtype))
            coord.pipeline.reset("acc")
            top = []
            for i in range(n0 - 1, len(seq) - 1):
                pr = torch.softmax(coord.logits(hid[i]).float(), -1)
                v, ix = torch.topk(pr, 5)
                top.append((ix.tolist(), v.tolist()))
        answers.append({"prompt": prompt, "n0": n0, "seq": seq, "top": top, "gen_s": gen_s})
        print(json.dumps({"prompt": prompt[:40], "tokens": len(seq) - n0,
                          "big_tok_s": round((len(seq) - n0) / gen_s, 2)}), "|", repr(res.text[:80]), flush=True)
    del coord, runner
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    # ---- phase 2: the drafter reads the same text ---------------------------
    drafter = Drafter(small, dev)
    tot = {"n": 0, "exact": 0, "top2": 0, "top4": 0, "lookup_fired": 0, "lookup_right": 0,
           "close": 0}
    runs = []
    per_prompt = []
    for ans in answers:
        seq, n0 = ans["seq"], ans["n0"]
        with torch.no_grad(), GPU_LOCK:
            drafter.runner.reset("acc")
            index = torch.tensor(seq, device=dev)
            out = drafter.runner.forward("acc", 0, drafter.embed.index_select(0, index).to(drafter.dtype))
            drafter.runner.reset("acc")
            small_logits = drafter._logits(out[n0 - 1:len(seq) - 1]).float().cpu()
        p = {"n": 0, "exact": 0, "top2": 0, "top4": 0, "lookup_right": 0, "lookup_fired": 0, "close": 0}
        run = 0
        for j, pos in enumerate(range(n0, len(seq))):
            want = seq[pos]
            top4 = torch.topk(small_logits[j], 4).indices.tolist()
            p["n"] += 1
            hit = top4[0] == want
            p["exact"] += hit
            p["top2"] += want in top4[:2]
            p["top4"] += want in top4
            if hit:
                run += 1
            else:
                runs.append(run)
                run = 0
            prev = seq[:pos]
            key = prev[-3:]
            guess = None
            for i in range(len(prev) - 4, -1, -1):
                if prev[i:i + 3] == key:
                    guess = prev[i + 3]
                    break
            if guess is not None:
                p["lookup_fired"] += 1
                p["lookup_right"] += guess == want
            bix, bval = ans["top"][j]
            d = top4[0]
            p["close"] += int(bool(hit or (d in bix[:3] and bval[bix.index(d)] >= 0.5 * bval[0])))
        runs.append(run)
        for k in tot:
            tot[k] += p[k]
        per_prompt.append({"prompt": ans["prompt"][:40], "tokens": p["n"],
                           "exact": round(p["exact"] / p["n"], 3), "top2": round(p["top2"] / p["n"], 3),
                           "top4": round(p["top4"] / p["n"], 3), "close": round(p["close"] / p["n"], 3)})
        print(json.dumps(per_prompt[-1]), flush=True)

    n = tot["n"]
    rate = {k: round(tot[k] / n, 3) for k in ("exact", "top2", "top4", "close")}
    rate["lookup_fires"] = round(tot["lookup_fired"] / n, 3)
    rate["lookup_precision"] = round(tot["lookup_right"] / max(1, tot["lookup_fired"]), 3)

    def speed(a, L, B):
        a = min(a, 0.995)
        k = a / (1 - a)
        return round((k + 1) / (L + k * B) * 1000, 2)

    chains = {"home today (L392,B203)": (392, 203), "laptop 2x faster (L325,B101)": (325, 101),
              "internet MoE chain (L500,B30)": (500, 30)}
    est = {name: {m: speed(rate[m], L, B) for m in ("exact", "top2", "close")}
           for name, (L, B) in chains.items()}
    summary = {"tokens": n, "rates": rate, "mean_exact_run": round(sum(runs) / max(1, len(runs)), 2),
               "estimated_tok_s": est, "per_prompt": per_prompt,
               "note": "top2 = upper bound for backup guesses (assumes every miss covered by the 2nd guess)"}
    print(json.dumps(summary, indent=1))
    with open("accept_rate_result.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
