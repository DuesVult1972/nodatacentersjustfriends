"""A/B of the Deep Brief's last step (Decision #183): one writer vs skeleton + sections
at once, both written from the SAME research (brief=ab), one after the other, on the live
host. Saves each pair for a side-by-side read; timings are in the host log (brief_ab).

    .venv/bin/python scripts/brief_ab.py [out.jsonl]
"""
import json
import ssl
import sys
import time
import urllib.request

HOST = "https://localhost:8800"
REQUESTS = [
    "Plan a 5-day family trip to Florida in March from Charlotte with two kids under 8.",
    "I want to start a weekend food truck selling hummus wraps in Greenville SC. What's the plan?",
    "Help me plan converting my one-car garage into a home gym on about $3,000.",
    "I want to learn enough Spanish in 6 months to hold a basic conversation. Give me a plan.",
    "Plan a surprise 40th birthday party for 30 people in my backyard in October.",
]
ctx = ssl._create_unverified_context()


def call(path, body=None):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
        return json.loads(r.read())


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/brief_ab.jsonl"
    for q in REQUESTS:
        t = time.time()
        j = call("/jobs", {"mode": "heavy", "split": True, "brief": "ab", "max_tokens": 600,
                           "messages": [{"role": "user", "content": q}]})
        while j["status"] not in ("ready", "failed", "cancelled"):
            time.sleep(5)
            j = call(f"/jobs/{j['id']}")
        rec = {"request": q, "status": j["status"], "error": j.get("error"),
               "seconds": round(time.time() - t, 1), "text": j["text"]}
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec[k] for k in ("request", "status", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
