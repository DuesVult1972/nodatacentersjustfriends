"""Score small drafters on the saved 14B answers with the same metrics as EAGLE.
    PYTHONPATH=. .venv/bin/python scripts/drafter_compare.py models/Qwen3-0.6B models/Qwen3-1.7B
step1 = next word right; top4 = right word in top 4; mean_accepted = words in a row a
free-running draft (up to 8) gets right from each position."""
import json, sys, time
import torch
from mesh.stream import Drafter
from mesh.qwen3 import GPU_LOCK
d = torch.load("logs/eagle_taps.pt", weights_only=False)
seqs = d["seqs"]
out = {}
for path in sys.argv[1:]:
    dr = Drafter(path, "mps")
    s1 = t4 = n = 0; runs = []; t0 = time.time()
    with torch.no_grad(), GPU_LOCK:
        for n0, seq in seqs:
            dr.runner.reset("a")
            h = dr.runner.forward("a", 0, dr.embed.index_select(0, torch.tensor(seq, device="mps")).to(dr.dtype))
            lg = dr._logits(h).float()
            dr.runner.truncate("a", n0)
            for i in range(n0 - 1, len(seq) - 1):
                top = torch.topk(lg[i], 4).indices.tolist()
                n += 1; s1 += top[0] == seq[i + 1]; t4 += seq[i + 1] in top
                # free-running chain from true prefix seq[:i+1]
                acc, tok, pos = 0, top[0], i + 1
                while pos < len(seq) and acc < 8 and tok == seq[pos]:
                    acc += 1
                    if pos + 1 >= len(seq) or acc >= 8: break
                    hh = dr.runner.forward("a", pos, dr.embed.index_select(0, torch.tensor([tok], device="mps")).to(dr.dtype))
                    tok = int(dr._logits(hh[-1:]).argmax()); pos += 1
                runs.append(acc)
                dr.runner.truncate("a", i + 1)   # back to the true prefix, add the true word
                dr.runner.forward("a", i + 1, dr.embed.index_select(0, torch.tensor([seq[i + 1]], device="mps")).to(dr.dtype))
            dr.runner.reset("a")
    out[path] = {"step1_exact": round(s1 / n, 3), "top4": round(t4 / n, 3),
                 "mean_accepted": round(sum(runs) / len(runs), 2), "s": round(time.time() - t0)}
    print(path, json.dumps(out[path]), flush=True)
    del dr; torch.mps.empty_cache()
json.dump(out, open("logs/drafter_compare.json", "w"), indent=1)
