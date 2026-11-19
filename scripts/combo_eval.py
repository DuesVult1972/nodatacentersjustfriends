"""0.6B + EAGLE translator together (no training): mix their word probabilities.
    PYTHONPATH=. .venv/bin/python scripts/combo_eval.py models/Qwen3-0.6B models/Qwen3-14B-eagle3-tw
Uses the saved 14B answers + taps (logs/eagle_taps.pt). step1 = next word right."""
import json, sys
import torch
from mesh.stream import Drafter
from mesh.eagle import Eagle3
from mesh.qwen3 import GPU_LOCK, load_config, load_edges
d = torch.load("logs/eagle_taps.pt", weights_only=False)
seqs, cuts, q4 = d["seqs"], d["cuts"], d["q4"]
small, head = sys.argv[1], sys.argv[2]
dr = Drafter(small, "mps")
V = 151936
P_s, P_e, tgt = [], [], []
with torch.no_grad(), GPU_LOCK:
    for n0, seq in seqs:
        dr.runner.reset("a")
        h = dr.runner.forward("a", 0, dr.embed.index_select(0, torch.tensor(seq, device="mps")).to(dr.dtype))
        dr.runner.reset("a")
        lg = dr._logits(h).float()[n0 - 1:len(seq) - 1]     # row j guesses seq[n0+j]
        P_s.append(torch.log_softmax(lg[:, :V], -1).cpu()); tgt += seq[n0:]
del dr; torch.mps.empty_cache()
cfg, _ = load_config("models/Qwen3-14B-AWQ")
embed, _, _ = load_edges("models/Qwen3-14B-AWQ", cfg, dtype=torch.float16, device="mps")
eg = Eagle3(head, "mps")
ids = torch.arange(32000, device="mps"); tid = eg.to_target(ids).cpu()
with torch.no_grad():
    for (n0, seq), t in zip(seqs, q4):
        hid = eg.fuse(*(t[c].to("mps") for c in cuts))
        emb = embed.index_select(0, torch.tensor(seq[1:], device="mps"))
        eg.reset("e"); _, lg = eg.layer("e", 0, emb, hid[:-1])
        lp = torch.log_softmax(lg.float(), -1).cpu()[n0 - 2:len(seq) - 2]   # row guesses seq[n0+j]
        full = torch.full((lp.shape[0], V), -30.0); full[:, tid] = lp
        P_e.append(full)
Ps, Pe, T = torch.cat(P_s), torch.cat(P_e), torch.tensor(tgt)
assert Ps.shape == Pe.shape, (Ps.shape, Pe.shape)
res = {}
for w in [0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 1e9]:
    mix = Pe if w == 1e9 else Ps + w * Pe
    top = mix.topk(4, -1).indices
    res[str(w)] = {"step1": round(float((top[:, 0] == T).float().mean()), 3),
                   "top2": round(float((top[:, :2] == T[:, None]).any(-1).float().mean()), 3),
                   "top4": round(float((top == T[:, None]).any(-1).float().mean()), 3)}
    print(f"weight on translator {w}: {res[str(w)]}", flush=True)
json.dump(res, open("logs/combo_eval.json", "w"), indent=1)
