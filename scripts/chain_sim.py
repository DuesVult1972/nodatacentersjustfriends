#!/usr/bin/env python3
"""Device-to-device chain vs star on the 235B's shape, 2026-11-25.

    PYTHONPATH=. .venv/bin/python scripts/chain_sim.py

Star (today): host -> device -> host for every device, 2 internet legs each.
Chain: host -> device 1 -> device 2 -> ... -> host over WebRTC, 1 leg each.
8 simulated devices + the host keeping 4 of 28 layers, +50 ms each way per leg.
Answers must be word for word the same; chain_fallback events are counted.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

sys.path.insert(0, "scripts")
import simfleet as sf  # noqa: E402

WAN_MS = 50.0
TOKENS = 48
PROMPTS = ["Explain how a refrigerator works in one paragraph.",
           "Give step by step instructions to change a flat bicycle tyre."]


def ask(prompt, **kw):
    req = urllib.request.Request(sf.HOST + "/chat", method="POST",
                                 data=json.dumps({"prompt": prompt, "max_tokens": TOKENS,
                                                  "wan_ms": WAN_MS, **kw}).encode())
    return urllib.request.urlopen(req, timeout=900).read().decode()


def rate(r, mark):
    done = [e for e in r.events()[mark:] if e.get("event") == "chat_done"]
    ms = (done[-1].get("timing") or {}).get("ms_per_token") if done else None
    return round(1000 / ms, 2) if ms else None, ms


def main() -> int:
    r = sf.Run("chain", workers=8, mac_max=4, budgets=["ios=52"], grace=6)
    rows, ok = [], True
    try:
        for i in range(8):
            r.sim(f"d{i}", probe={"ms_per_layer": 12 + 2 * (i % 4), "kind": "ios"})
        r.wait("chat_ready", timeout=300)
        ask("Say hi.", chain=True)                       # opens the links once
        for prompt in PROMPTS:
            for chain in (False, True):
                mark = len(r.events())
                text = ask(prompt, chain=chain)
                tok_s, ms = rate(r, mark)
                fb = sum(1 for e in r.events()[mark:] if e.get("event") == "chain_fallback")
                rows.append({"prompt": prompt[:30], "mode": "chain" if chain else "star",
                             "decode_tok_s": tok_s, "ms_per_word": ms, "fallbacks": fb, "text": text})
            same = rows[-1]["text"] == rows[-2]["text"]
            ok &= same and rows[-1]["fallbacks"] == 0
            for row in rows[-2:]:
                print(json.dumps({k: v for k, v in row.items() if k != "text"} | {"same_text": same}), flush=True)
        print("chain links opened:", sum(1 for e in r.events() if "chain link" in str(e.get("msg", ""))))
    finally:
        r.stop()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
