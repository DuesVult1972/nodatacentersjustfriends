"""The one device test (2026-11-18/19): run once the device pages are open.

    PYTHONPATH=. .venv/bin/python scripts/motherboard_test.py https://localhost:8780 host.log

Waits for the chain, then, in order (each step logged, report written at the end
even if a step fails):
  1. baseline       plain decoding, 3 prompts            -> reference token ids
  2. echo           pass-through network test, 300 rounds
  3. stream exact   windows 2 / 4 / 6 / 8 (+ copy-guessing) -> must equal baseline
  4. internet       plain vs stream with 40 ms added per network leg
  5. close-enough   lossy mode, one run (reported, not required to match)
  6. throughput     4 plain chats at once
  7. device diag    per-device kernel tuning + timing lines from the host log
"""
from __future__ import annotations

import json
import ssl
import sys
import threading
import time
import urllib.request

PROMPTS = [
    "Explain how a refrigerator works in one paragraph.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Tell a short story about a lighthouse keeper and a storm.",
]
MAX_TOKENS = 96
import os  # noqa: E402
_D = [p for p in os.environ.get("NODATACENTERSJUSTFRIENDS_DRAFT", "").split(",") if p]
SMALL = _D[1] if len(_D) > 1 else None  # second drafter listed = the comparison one
CTX = ssl._create_unverified_context()


def get(host, path, timeout=600):
    return urllib.request.urlopen(host + path, timeout=timeout, context=CTX).read().decode()


def chat(host, prompt, **kw):
    req = urllib.request.Request(host + "/chat", method="POST", data=json.dumps(
        {"prompt": prompt, "max_tokens": MAX_TOKENS, **kw}).encode())
    t0 = time.time()
    text = urllib.request.urlopen(req, timeout=900, context=CTX).read().decode()
    return text, time.time() - t0


def events(log_path, kind, after=0):
    out = []
    raw = open(log_path, errors="replace").read().replace('}{"event"', '}\n{"event"')
    for line in raw.splitlines():
        if line.startswith("{") and f'"event": "{kind}"' in line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out[after:]


def main(host: str, log_path: str) -> None:
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
    out_path = f"motherboard_report_{time.strftime('%Y%m%d_%H%M')}.json"

    def save():
        with open(out_path, "w") as f:
            json.dump(report, f, indent=1)

    print("waiting for the chain...", flush=True)
    while True:
        try:
            st = json.loads(get(host, "/status", 10))
            if st.get("peers"):
                break
            print("  " + str(st.get("status")), flush=True)
        except Exception as exc:  # noqa: BLE001
            print("  host not answering:", exc, flush=True)
        time.sleep(10)
    report["chain"] = st
    print("chain:", [p["name"] for p in st["peers"]], flush=True)

    def step(name, fn):
        print(f"--- {name}", flush=True)
        try:
            report["steps"][name] = fn()
        except Exception as exc:  # noqa: BLE001
            report["steps"][name] = {"error": str(exc)}
            print("    FAILED:", exc, flush=True)
        print("    " + json.dumps(report["steps"][name])[:600], flush=True)
        save()

    for _ in range(60):                                         # warm up (503 until ready)
        try:
            chat(host, "Say hello.", max_tokens=8)
            break
        except Exception as exc:  # noqa: BLE001
            print("  not ready:", exc, flush=True)
            time.sleep(10)
    chat(host, "Say hello.", max_tokens=8, mode="stream")       # loads the drafter

    ref = {}

    def baseline():
        n0 = len(events(log_path, "chat_done"))
        rows = []
        for p in PROMPTS:
            _, wall = chat(host, p)
            e = events(log_path, "chat_done", n0)[-1]
            ref[p] = e["token_ids"]
            rows.append({"prompt": p[:30], "tok_s": e["timing"].get("tok_per_s"),
                         "ms_per_token": e["timing"].get("ms_per_token"),
                         "stages": e["timeline"]["stages"], "wall_s": round(wall, 1)})
        return {"runs": rows, "mean_tok_s": round(sum(r["tok_s"] for r in rows) / len(rows), 2)}

    def echo():
        return json.loads(get(host, "/bench/echo?n=300&bytes=10240"))

    def stream_run(**kw):
        n0 = len(events(log_path, "stream_done"))
        rows, same = [], True
        for p in PROMPTS:
            chat(host, p, mode="stream", **kw)
            e = events(log_path, "stream_done", n0)[-1]
            n0 += 1
            match = e["token_ids"] == ref.get(p)
            same &= match
            rows.append({"prompt": p[:30], "tok_s": e["tok_per_s"], "accept": e["accept_rate"],
                         "match_baseline": match, "stats": e["stats"],
                         "busy_pct": {s["name"]: s["busy_pct"] for s in e["stages"]},
                         "error": e.get("error")})
        return {"opts": kw, "all_match": same, "runs": rows,
                "mean_tok_s": round(sum(r["tok_s"] for r in rows) / len(rows), 2)}

    def stream_windows():
        res = {w: stream_run(window=w) for w in (4, 6, 8)}
        best = max(res, key=lambda w: res[w]["mean_tok_s"] if res[w]["all_match"] else -1)
        report["best_window"] = best
        return res

    def internet():
        n0 = len(events(log_path, "chat_done"))
        chat(host, PROMPTS[0], wan_ms=40)
        plain = events(log_path, "chat_done", n0)[-1]["timing"].get("tok_per_s")
        s = stream_run(window=max(8, report.get("best_window", 6)), wan_ms=40)
        return {"wan_ms_per_leg": 40, "plain_tok_s": plain, "stream": s}

    def small_drafter():
        # same chain, old 0.6B drafter, best window: is the bigger drafter worth it?
        return stream_run(window=report.get("best_window", 6), draft=SMALL)

    def close_enough():
        return stream_run(window=report.get("best_window", 6), close_enough=True)

    def throughput():
        n0 = len(events(log_path, "chat_done"))
        t0 = time.time()
        th = [threading.Thread(target=chat, args=(host, p)) for p in PROMPTS + PROMPTS[:1]]
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.time() - t0
        done = events(log_path, "chat_done", n0)
        toks = sum(e["tokens"] for e in done)
        return {"chats": len(th), "wall_s": round(wall, 1), "total_tok_s": round(toks / wall, 2)}

    def diag():
        lines = []
        raw = open(log_path, errors="replace").read()
        for key in ("matvec tune", "timing over", "gpu: empty", "keep-warm"):
            i = 0
            while True:
                i = raw.find(key, i)
                if i < 0:
                    break
                lines.append(raw[i:raw.find('"', i)][:300])
                i += 1
        return {"lines": lines[-40:]}

    step("1 baseline", baseline)
    step("2 echo", echo)
    step("3 stream exact", stream_windows)
    if SMALL:
        step("3b old drafter 0.6B", small_drafter)
    step("4 internet 40ms", internet)
    step("5 close-enough (lossy)", close_enough)
    step("6 throughput 4 chats", throughput)
    step("7 device diag", diag)

    b = report["steps"].get("1 baseline", {}).get("mean_tok_s")
    w = report.get("best_window")
    s = report["steps"].get("3 stream exact", {}).get(w, {}) if w else {}
    s06 = report["steps"].get("3b old drafter 0.6B", {})
    report["headline"] = {"baseline_tok_s": b, "stream_tok_s": s.get("mean_tok_s"),
                          "stream_0p6b_tok_s": s06.get("mean_tok_s"),
                          "stream_matches_baseline": s.get("all_match"), "best_window": w}
    save()
    print("\nHEADLINE:", json.dumps(report["headline"]), "\nreport:", out_path, flush=True)


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), sys.argv[2])
