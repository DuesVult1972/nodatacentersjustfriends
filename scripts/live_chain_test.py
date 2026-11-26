"""Live internet-chain tests while outside devices are online (11-26).

    .venv/bin/python scripts/live_chain_test.py [tokens]

A plain chain (host star), B device-to-device chain (WebRTC between homes),
C four answers at once, D Scout's pool on an outside device. Numbers come from
the host log (chat_done timing, job_done)."""
import json
import ssl
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOST = "https://localhost:8800"
LOG = Path.home() / ".nodatacentersjustfriends/online/host.log"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
ctx = ssl._create_unverified_context()
PROMPTS = ["Explain how a refrigerator keeps food cold, step by step.",
           "Write a short story about a fox who learns to share.",
           "Write a Python function that checks if a word is a palindrome, with comments."]


def post(path, body, timeout=900):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        return r.read().decode()


def get(path):
    with urllib.request.urlopen(HOST + path, context=ctx, timeout=30) as r:
        return json.loads(r.read())


def events(after: int, name: str):
    out = []
    with open(LOG) as f:
        for i, line in enumerate(f):
            if i >= after and line.startswith("{") and f'"event": "{name}"' in line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def mark():
    return sum(1 for _ in open(LOG))


def chats(label, chain):
    m = mark()
    texts = [post("/chat", {"prompt": p, "max_tokens": N, "chain": chain}) for p in PROMPTS]
    done = events(m, "chat_done")
    t = [d.get("timing") or {} for d in done]
    print(json.dumps({"test": label, "tok_per_s": [x.get("tok_per_s") for x in t],
                      "ms_per_token": [x.get("ms_per_token") for x in t],
                      "stage_compute_ms": t[0].get("stage_compute_ms") if t else None,
                      "network_and_overhead_ms": [x.get("network_and_overhead_ms") for x in t]}), flush=True)
    return texts


def at_once(k):
    m = mark()
    t0 = time.time()
    th = [threading.Thread(target=post, args=("/chat", {"prompt": PROMPTS[i % 3], "max_tokens": N})) for i in range(k)]
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t0
    gen = sum(d.get("generated", 0) for d in events(m, "chat_done"))
    print(json.dumps({"test": f"{k} at once", "wall_s": round(wall, 1), "tokens": gen,
                      "total_tok_per_s": round(gen / wall, 2)}), flush=True)


def scout_pool():
    m = mark()
    j = json.loads(post("/jobs", {"mode": "light", "max_tokens": N,
                                   "messages": [{"role": "user", "content": PROMPTS[0]}]}))
    while j["status"] not in ("ready", "failed", "cancelled"):
        time.sleep(1)
        j = get(f"/jobs/{j['id']}")
    d = events(m, "job_done")
    print(json.dumps({"test": "Scout on the outside device's pool", "status": j["status"],
                      "job": d[-1] if d else None}), flush=True)


status = get("/status")
print(json.dumps({"chain": [(p["name"], p["layers"]) for p in status.get("peers", [])],
                  "devices": [(d["name"], d.get("state"), d.get("layers"), d.get("pool")) for d in status["devices"]]}))
plain = chats("A plain (host star)", False)
chained = chats("B device-to-device chain", True)
print(json.dumps({"same_text_A_vs_B": plain == chained}))
at_once(1)
at_once(4)
scout_pool()
