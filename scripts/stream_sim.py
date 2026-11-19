import sys, json, time, urllib.request
sys.path.insert(0, 'scripts'); sys.argv = ['x']
import simfleet as sf
P = ["Write two sentences about the ocean.", "List the first five planets from the sun."]
def ask(prompt, **kw):
    req = urllib.request.Request(sf.HOST + "/chat", method="POST",
        data=json.dumps({"prompt": prompt, "max_tokens": 40, **kw}).encode())
    return urllib.request.urlopen(req, timeout=600).read().decode()
r = sf.Run("stream", workers=3, mac_max=10, budgets=("ios=110",), extra=("--draft-model", "models/Qwen3-0.6B"))
try:
    for n in ("a", "b", "c"): r.sim(n, probe={"ms_per_layer": 12, "kind": "ios"}, slow_ms=4)
    r.wait("chat_ready")
    for p in P:
        base = ask(p)
        for kw in ({"mode": "stream"}, {"mode": "stream", "draft_noise": 0.35}, {"mode": "stream", "draft_noise": 0.35, "wan_ms": 15}, {"mode": "stream", "window": 2}):
            got = ask(p, **kw)
            print(("SAME " if got == base else "DIFF ") + json.dumps(kw), "" if got == base else f"\n  base={base!r}\n  got ={got!r}")
    ev = [e for e in r.events() if e.get("event") in ("chat_done", "stream_done")]
    for e in ev:
        t = e.get("timing", {})
        print(e["event"], e.get("tok_per_s") or (t.get("tok_per_s")), e.get("accept_rate"), e.get("stats"), [ (s["name"], s["busy_pct"]) for s in e.get("stages", []) if "busy_pct" in s] if e["event"]=="stream_done" else "", e.get("error",""))
finally:
    r.stop()
