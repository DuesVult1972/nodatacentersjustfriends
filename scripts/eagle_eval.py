"""Does the ready-made EAGLE-3 translator guess the 14B better than the drafters? (Mac only)

    PYTHONPATH=. .venv/bin/python scripts/eagle_eval.py models/Qwen3-14B-AWQ models/Qwen3-14B-eagle3

The 14B (all 40 layers, 4-bit, on the Mac) writes each answer greedily; one
teacher-forced pass captures the inputs of the tap layers. Then the EAGLE head
  step1    guesses each next word from the 14B state one word back (same info the
           drafter has)                                  -> compare with 0.6B exact 59.9%
  run      keeps guessing on its own output up to 8 words -> mean words accepted per check
Also tries a second tap choice in case this checkpoint used another convention.
"""
from __future__ import annotations

import json
import sys
import time

import torch

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Tell a short story about a lighthouse keeper and a storm.",
    "What are the main causes of inflation? Answer in a few sentences.",
]
TOKENS = 96
MAXRUN = 8


def main(big: str, eagle_dir: str, only_main: bool = False) -> None:
    from mesh import host as H
    from mesh.coordinator import Coordinator
    from mesh.eagle import Eagle3, tap_layers
    from mesh.gpucheck import dequantized_blocks
    from mesh.qwen3 import BlockRunner, load_config

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg, _ = load_config(big)
    H.MAC_WEIGHTS["format"] = "q4"
    t0 = time.time()
    blocks = dequantized_blocks(big, 0, cfg.layers, dtype=torch.float16, device=dev, q4mac=True)
    full = BlockRunner(cfg, blocks, 0, device=dev, dtype=torch.float16)
    coord = Coordinator(big, H.HostPipeline([H.LocalStage(full, (0, cfg.layers))], cfg),
                        device=dev, dtype=torch.float32)
    print(f"14B loaded {time.time() - t0:.0f} s", flush=True)
    eg = Eagle3(eagle_dir, dev)
    print("eagle keys:", eg.keys[:20], flush=True)

    def taps_for(seq, cuts):
        """Run seq through the 14B in pieces; return {layer: input hidden}."""
        cuts = sorted(set(cuts))
        bounds = [0] + cuts + [cfg.layers]
        x = coord.embed.index_select(0, torch.tensor(seq, device=dev)).to(torch.float16)
        out = {}
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a in cuts:
                out[a] = x
            r = BlockRunner(cfg, blocks[a:b], a, device=dev, dtype=torch.float16)
            x = r.forward("tf", 0, x)
            del r
        out["final"] = x
        return out

    answers = []
    for p in PROMPTS:
        ids = coord.chat_ids(p)
        res = coord.generate_ids(ids, max_tokens=TOKENS, temperature=0.0)
        answers.append((len(ids), res.tokens))
        print("answer:", repr(res.text[:70]), flush=True)

    choices = {"eagle3 (2,L/2,L-3)": tap_layers(cfg.layers),
               "alt (1,L/2-1,L-4)": (1, cfg.layers // 2 - 1, cfg.layers - 4)}
    if only_main:
        choices = dict(list(choices.items())[:1])
    report = {}
    with torch.no_grad():
        for name, cuts in choices.items():
            s1 = n1 = 0
            runs = []
            for n0, seq in answers:
                t = taps_for(seq, cuts)
                tf = torch.stack([coord.logits(t["final"][i]).float().argmax() for i in
                                  range(n0 - 1, len(seq) - 1)]).cpu().tolist()
                same = sum(a == b for a, b in zip(tf, seq[n0:])) / len(tf)
                print(f"  split-pass sanity: 14B reproduces its own words {same:.3f}", flush=True)
                hid = eg.fuse(t[cuts[0]], t[cuts[1]], t[cuts[2]])
                emb = coord.embed.index_select(0, torch.tensor(seq[1:], device=dev))
                eg.reset("e")
                hout, lg = eg.layer("e", 0, emb, hid[:-1])
                pred = eg.to_target(lg.argmax(-1)).tolist()     # pred[i] guesses seq[i+2]
                base_k, base_v = eg.kv["e"]
                for i in range(n0 - 2, len(seq) - 2):
                    ok = pred[i] == seq[i + 2]
                    s1 += ok
                    n1 += 1
                    # free-running chain from position i
                    eg.kv["r"] = (base_k[:i + 1], base_v[:i + 1])
                    chain = eg.draft("r", i, hout[i], pred[i], coord.embed,
                                     min(MAXRUN, len(seq) - 2 - i))
                    acc = 0
                    for j, tk in enumerate(chain):
                        if tk != seq[i + 2 + j]:
                            break
                        acc += 1
                    runs.append(acc)
            report[name] = {"step1_exact": round(s1 / n1, 3),
                            "mean_accepted_per_check": round(sum(runs) / len(runs), 2),
                            "positions": n1}
            print(name, json.dumps(report[name]), flush=True)

    def speed(acc, L, B):
        # chain of `acc` accepted words + 1 bonus per round trip, pipelined (rough)
        return round((acc + 1) / (L + acc * B) * 1000, 2)

    best = max(report.values(), key=lambda r: r["mean_accepted_per_check"])
    a = best["mean_accepted_per_check"]
    summary = {"rates": report, "drafter_0p6b": {"step1_exact": 0.599, "mean_run": 1.46},
               "est_tok_s_home(L392,B203)": speed(a, 392, 203),
               "est_tok_s_laptop2x(L325,B101)": speed(a, 325, 101)}
    print(json.dumps(summary, indent=1))
    with open(f"eagle_eval_{eagle_dir.rstrip('/').split('/')[-1]}.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
