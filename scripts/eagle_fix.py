"""Fit the drift correction: our Q4 14B's taps -> what the EAGLE head expects.

    PYTHONPATH=. .venv/bin/python scripts/eagle_fix.py head_dir

Uses logs/eagle_taps.pt (from eagle_drift.py). Closed-form, no gradient training:
for each tap layer and channel, a scale + offset that maps the Q4 value onto the
AWQ (quantized-once) value (least squares). Fitted on half the answers, scored on
the other half, then refitted on everything and saved next to the head as
tap_fix.pt (mesh/eagle.py applies it when present).
"""
from __future__ import annotations

import json
import sys

import torch


def fit(q, a, lam=1e-3):
    """Per-channel affine a ~= s*q + b."""
    qm, am = q.mean(0), a.mean(0)
    qc, ac = q - qm, a - am
    s = (qc * ac).sum(0) / ((qc * qc).sum(0) + lam)
    return s, am - s * qm


def main(head: str) -> None:
    sys.path.insert(0, ".")
    from scripts.eagle_drift import score
    from mesh.eagle import Eagle3

    d = torch.load("logs/eagle_taps.pt", weights_only=False)
    seqs, cuts, q4, awq = d["seqs"], d["cuts"], d["q4"], d["awq"]
    half = len(seqs) // 2

    def fit_on(idx):
        return {c: fit(torch.cat([q4[i][c] for i in idx]), torch.cat([awq[i][c] for i in idx]))
                for c in cuts}

    def apply(fx, taps):
        return [{c: t[c] * fx[c][0] + fx[c][1] for c in cuts} for t in taps]

    eg = Eagle3(head, "mps")
    from mesh.qwen3 import load_edges, load_config
    cfg, _ = load_config("models/Qwen3-14B-AWQ")
    embed, _, _ = load_edges("models/Qwen3-14B-AWQ", cfg, dtype=torch.float16, device="mps")
    test = list(range(half, len(seqs)))
    fx = fit_on(range(half))
    with torch.no_grad():
        res = {"q4_raw": score(eg, embed, [seqs[i] for i in test], [q4[i] for i in test], cuts),
               "q4_fixed": score(eg, embed, [seqs[i] for i in test],
                                 apply(fx, [q4[i] for i in test]), cuts),
               "awq": score(eg, embed, [seqs[i] for i in test], [awq[i] for i in test], cuts)}
    print(json.dumps({"head": head, "held_out": res}), flush=True)
    full = fit_on(range(len(seqs)))
    torch.save({c: (s.half(), b.half()) for c, (s, b) in full.items()}, f"{head}/tap_fix.pt")
    print("saved", f"{head}/tap_fix.pt")


if __name__ == "__main__":
    main(sys.argv[1])
