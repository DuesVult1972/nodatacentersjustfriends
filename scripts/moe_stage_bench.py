"""Real mixture-of-experts stage under continuous batching (2026-11-20).

    PYTHONPATH=. .venv/bin/python scripts/moe_stage_bench.py models/Qwen3-30B-A3B-2507-AWQ logs/queue_bench_*.jsonl [layers]

The MacBook's share of the REAL Qwen3-30B-A3B (layers 0..L-1, packed 4-bit, the
host's loader) run as one pipeline stage. n sessions decode together through
forward_multi on real text (prompts + the answers in a queue_bench trace, same
tokenizer). Measures, per batch size n: stage ms per step, ms per token, and the
real router's distinct experts per layer per step (vs the uniform-independent
estimate 128*(1-(1-8/128)^n)), plus an exactness check against row-by-row.
MEASURED on real weights; it is ONE stage, not the whole model.
"""
import json
import statistics
import sys
import time

import torch

import mesh.qwen3 as Q
from mesh.coordinator import Coordinator  # noqa: F401  (tokenizer via transformers below)
from mesh.gpucheck import dequantized_blocks
from mesh.qwen3 import BlockRunner, load_config, load_edges


def main(model, trace, layers=28):
    from transformers import AutoTokenizer
    cfg, _ = load_config(model)
    tok = AutoTokenizer.from_pretrained(model)
    rows = [json.loads(l) for l in open(trace)]
    reqs = sorted([r for r in rows if r.get("event") == "request" and r["n"] == 16],
                  key=lambda r: r["prompt"])
    import scripts.queue_bench as qb
    seqs = []
    for r in reqs:
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": qb.PROMPTS[r["prompt"]]}],
                         tokenize=False, add_generation_prompt=True, enable_thinking=False),
                         add_special_tokens=False)
        seqs.append((ids, r["token_ids"]))
    t = time.time()
    blocks = dequantized_blocks(model, 0, layers, dtype=torch.float16, device="mps", bits=4, q4mac=True)
    embed, _, _ = load_edges(model, cfg, dtype=torch.float16, device="mps")
    r = BlockRunner(cfg, blocks, 0, device="mps", dtype=torch.float16, max_sessions=40)
    print(f"loaded {layers} real layers in {time.time() - t:.0f} s", flush=True)
    E, K = cfg.experts, cfg.experts_per_tok
    out = {"model": model, "layers": layers, "kind": "MEASURED one stage, real weights, Mac M3"}
    with torch.no_grad():
        # exactness: batched vs row by row on real weights
        for s in range(3):
            ids, ans = seqs[s]
            r.forward(f"a{s}", 0, embed[torch.tensor(ids)])
            r.forward(f"b{s}", 0, embed[torch.tensor(ids)])
        x = embed[torch.tensor([seqs[s][1][0] for s in range(3)])]
        got = r.forward_multi([(f"a{s}", len(seqs[s][0])) for s in range(3)], x).float()
        want = torch.cat([r.forward(f"b{s}", len(seqs[s][0]), x[s:s + 1]) for s in range(3)]).float()
        rel = float((got - want).abs().max() / want.abs().max())
        out["batched_vs_rowwise_rel_diff"] = rel
        print("batched vs row-by-row rel diff", rel, flush=True)
        for s in range(3):
            r.reset(f"a{s}"); r.reset(f"b{s}")
        res = {}
        for n in (1, 2, 4, 8, 16):
            sess = [f"n{n}s{i}" for i in range(n)]
            for i in range(n):
                r.reset(sess[i])
                r.forward(sess[i], 0, embed[torch.tensor(seqs[i][0])])
            torch.mps.synchronize()
            steps, ms, distinct = 24, [], []
            for st in range(steps):
                items = [(sess[i], len(seqs[i][0]) + st) for i in range(n)]
                x = embed[torch.tensor([seqs[i][1][st] for i in range(n)])]
                Q.ROUTER_TRACE = []
                t0 = time.perf_counter()
                r.forward_multi(items, x)
                torch.mps.synchronize()
                dt = (time.perf_counter() - t0) * 1000
                tr, Q.ROUTER_TRACE = Q.ROUTER_TRACE, None
                if st >= 2:                       # skip warm-up steps
                    ms.append(dt)
                    distinct.append(statistics.mean(len(torch.unique(t)) for t in tr))
            for i in range(n):
                r.reset(sess[i])
            uni = E * (1 - (1 - K / E) ** n)
            res[n] = {"stage_ms": round(statistics.median(ms), 1),
                      "ms_per_token": round(statistics.median(ms) / n, 2),
                      "distinct_experts_per_layer": round(statistics.mean(distinct), 1),
                      "uniform_estimate": round(uni, 1),
                      "experts_read_vs_single": round(statistics.mean(distinct) / K, 2)}
            print(n, json.dumps(res[n]), flush=True)
        out["by_batch"] = res
    json.dump(out, open(f"logs/moe_stage_bench_{time.strftime('%Y%m%d_%H%M')}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 28)
