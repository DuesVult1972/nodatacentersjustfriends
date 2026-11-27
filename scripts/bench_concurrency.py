"""Total words per second with 1, 2, 4, 8 answers at once on the live host (11-26 benchmark).
    .venv/bin/python scripts/bench_concurrency.py 80 1,2,4,8"""
import json
import ssl
import sys
import threading
import time
import urllib.request

HOST = "https://localhost:8800"
from pathlib import Path
LOG = Path.home() / ".nodatacentersjustfriends/online/host.log"


def mark():
    with open(LOG) as f:
        return sum(1 for _ in f)


def generated_since(m):
    n = 0
    with open(LOG) as f:
        for i, line in enumerate(f):
            if i >= m and '"event": "chat_done"' in line:
                try:
                    n += json.loads(line).get("generated", 0)
                except ValueError:
                    pass
    return n
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
LEVELS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8").split(",")]
CHAIN = len(sys.argv) > 3 and sys.argv[3] == "chain"      # devices pass work straight to each other
ctx = ssl._create_unverified_context()
PROMPTS = ["Explain how a refrigerator keeps food cold, step by step.",
           "Write a short story about a fox who learns to share.",
           "Write a Python function that checks if a word is a palindrome, with comments.",
           "What are three good habits for saving money? Explain each."]


def post(body):
    req = urllib.request.Request(HOST + "/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=ctx, timeout=1800) as r:
        return r.read()


status = json.loads(urllib.request.urlopen(HOST + "/status", context=ctx, timeout=30).read())
print(json.dumps({"chain": status.get("chain"), "devices": [(d["name"], d["state"], d.get("layers"), d.get("model"))
                                                             for d in status.get("devices", []) if d["state"] != "standby"]}), flush=True)
post({"prompt": "Say hi.", "max_tokens": 8})          # warm
for k in LEVELS:
    out, errs = [], []

    def one(i):
        try:
            out.append(post({"prompt": PROMPTS[i % len(PROMPTS)], "max_tokens": N, "chain": CHAIN}))
        except Exception as e:  # noqa: BLE001
            errs.append(str(e)[:120])

    m = mark()
    t = time.time()
    th = [threading.Thread(target=one, args=(i,)) for i in range(k)]
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t
    time.sleep(1)
    toks = generated_since(m)
    print(json.dumps({"chain": CHAIN, "at_once": k, "wall_s": round(wall, 1), "words": toks, "total_words_per_s": round(toks / wall, 2),
                      "per_answer_words_per_s": round(toks / wall / max(1, k), 2), "errors": errs[:2]}), flush=True)
