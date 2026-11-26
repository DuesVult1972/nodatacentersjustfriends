#!/usr/bin/env python3
"""Time warp (assembly line, mesh/stream.py) on the 235B's shape, 2026-11-25.

    PYTHONPATH=. .venv/bin/python scripts/timewarp_sim.py

Sam's research (Outputs/sam_speed_quality_research_2026-11-25.md) predicts that
guessing ahead without waiting gains more the longer the chain is:
    tok/s = 1 / ((1-h) * T_pass + h * s)
h = share of guesses that are right, T_pass = one trip through the chain,
s = the slowest stage. This measures it: 8 simulated devices + the host keeping 4
of 28 layers, +50 ms each way per hop, plain decoding vs time warp with the
guess hit rate pushed down on purpose (draft_noise). Every answer must be word
for word the same as plain decoding.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, "scripts")
import simfleet as sf  # noqa: E402

WAN_MS = 50.0
TOKENS = 64
PROMPTS = ["Explain how a refrigerator works in one paragraph.",
           "Give step by step instructions to change a flat bicycle tyre."]


def ask(prompt, **kw):
    req = urllib.request.Request(sf.HOST + "/chat", method="POST",
                                 data=json.dumps({"prompt": prompt, "max_tokens": TOKENS,
                                                  "wan_ms": WAN_MS, "chain": "chain" in sys.argv[1:],
                                                  **kw}).encode())
    t0 = time.time()
    text = urllib.request.urlopen(req, timeout=900).read().decode()
    return text, time.time() - t0


def main() -> int:
    if "draft8" in sys.argv[1:]:          # the drafter on the crew's own 8-bit values
        os.environ["NODATACENTERSJUSTFRIENDS_DRAFT_Q4"] = "0"
    r = sf.Run("timewarp", workers=8, mac_max=4, budgets=["ios=52"], grace=6,
               extra=("--draft-model", "models/Qwen3-0.6B"))
    rows = []
    try:
        for i in range(8):
            r.sim(f"d{i}", probe={"ms_per_layer": 12 + 2 * (i % 4), "kind": "ios"})
        r.wait("chat_ready", timeout=300)
        ask("Say hi.", mode="stream")                    # loads the drafter once
        if "oracle" in sys.argv[1:]:
            # guesses from the known plain answer, right with probability h: speed at
            # any hit rate (Scout's own is ~0.7; with a second guess ~0.8)
            for prompt in PROMPTS:
                mark = len(r.events())
                base, _ = ask(prompt)
                done = [e for e in r.events()[mark:] if e.get("event") == "chat_done"]
                ids = done[-1]["token_ids"]
                ms = (done[-1].get("timing") or {}).get("ms_per_token")
                rows.append({"prompt": prompt[:30], "mode": "plain", "decode_tok_s": round(1000 / ms, 2)})
                print(json.dumps(rows[-1]), flush=True)
                for h in ((0.8, 0.9, 0.95) if "chain" in sys.argv[1:] else (0.6, 0.7, 0.8, 0.9, 0.95)):
                    for window in ((12,) if "chain" in sys.argv[1:] else (8, 12)):
                        mark = len(r.events())
                        text, t = ask(prompt, mode="stream", oracle=ids, oracle_hit=h, window=window, lookup=False)
                        d = ([e for e in r.events()[mark:] if e.get("event") == "stream_done"] or [{}])[-1]
                        rows.append({"prompt": prompt[:30], "mode": f"timewarp w{window}", "set_h": h,
                                     "hit_rate": d.get("accept_rate"), "decode_tok_s": d.get("tok_per_s"),
                                     "same_text": text == base})
                        print(json.dumps(rows[-1]), flush=True)
            prompts_loop = []
        else:
            prompts_loop = PROMPTS
        for prompt in prompts_loop:
            mark = len(r.events())
            base, t_plain = ask(prompt)
            done = [e for e in r.events()[mark:] if e.get("event") == "chat_done"]
            ms = (done[-1].get("timing") or {}).get("ms_per_token") if done else None
            rows.append({"prompt": prompt[:30], "mode": "plain", "s": round(t_plain, 1),
                         "decode_tok_s": round(1000 / ms, 2) if ms else None})
            print(json.dumps(rows[-1]), flush=True)
            for noise in ((0.0,) if "draft8" in sys.argv[1:] else (0.0, 0.1, 0.2, 0.3, 0.4)):
                for window in (4, 8):
                    mark = len(r.events())
                    text, t = ask(prompt, mode="stream", draft_noise=noise, window=window, lookup=False)
                    done = [e for e in r.events()[mark:] if e.get("event") == "stream_done"]
                    d = done[-1] if done else {}
                    rows.append({"prompt": prompt[:30], "mode": f"timewarp w{window}", "noise": noise,
                                 "hit_rate": d.get("accept_rate"), "s": round(t, 1),
                                 "decode_tok_s": d.get("tok_per_s"),
                                 "same_text": text == base})
                    print(json.dumps(rows[-1]), flush=True)
    finally:
        r.stop()
    out = sf.WORK / "timewarp" / (("results_oracle" if "oracle" in sys.argv[1:] else "results") + ("_chain" if "chain" in sys.argv[1:] else "") + ".json")
    out.write_text(json.dumps(rows, indent=1))
    print("results:", out)
    return 0 if all(r.get("same_text", True) for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
