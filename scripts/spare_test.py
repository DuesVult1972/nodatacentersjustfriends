"""Two guesses in flight on the real devices (run after the device pages are refreshed).
    NODATACENTERSJUSTFRIENDS_DRAFT=models/Qwen3-1.7B,models/Qwen3-0.6B PYTHONPATH=. .venv/bin/python scripts/spare_test.py https://localhost:8780 host.log
For each drafter: assembly line one guess vs two guesses (spare lane); every
answer must equal plain decoding."""
import json, os, sys, time
sys.path.insert(0, "scripts")
from motherboard_test import PROMPTS, chat, events, get

def main(host, log):
    drafts = [p for p in os.environ.get("NODATACENTERSJUSTFRIENDS_DRAFT", "models/Qwen3-0.6B").split(",") if p]
    while True:                              # host may still be starting
        try:
            if json.loads(get(host, "/status", 10)).get("peers"):
                break
        except Exception as e:  # noqa: BLE001
            print("host not ready:", e, flush=True)
        time.sleep(10)
    for _ in range(60):
        try:
            chat(host, "Say hello.", max_tokens=8); break
        except Exception as e:  # noqa: BLE001
            print("not ready", e, flush=True); time.sleep(10)
    for d in drafts:
        chat(host, "Say hello.", max_tokens=8, mode="stream", draft=d)
    ref, rep = {}, {"started": time.strftime("%H:%M"), "runs": {}}
    n0 = len(events(log, "chat_done"))
    for p in PROMPTS:
        chat(host, p)
        e = events(log, "chat_done", n0)[-1]; n0 += 1
        ref[p] = e["token_ids"]
        rep.setdefault("plain_tok_s", []).append(e["timing"].get("tok_per_s"))
    print("plain", rep["plain_tok_s"], flush=True)
    for d in drafts:
        for name, kw in (("one guess", {}), ("two guesses sw2", {"spare": True, "spare_window": 2}),
                         ("two guesses sw3", {"spare": True, "spare_window": 3})):
            rows = []
            for p in PROMPTS:
                k = len(events(log, "stream_done"))
                chat(host, p, mode="stream", window=6, draft=d, **kw)
                e = events(log, "stream_done", k)[-1]
                rows.append({"tok_s": e["tok_per_s"], "match": e["token_ids"] == ref[p],
                             "stats": e["stats"], "error": e.get("error"),
                             "busy": {s["name"]: s["busy_pct"] for s in e["stages"]}})
            key = f"{d.split('/')[-1]} {name}"
            rep["runs"][key] = {"mean_tok_s": round(sum(r["tok_s"] for r in rows) / len(rows), 2),
                                "all_match": all(r["match"] for r in rows), "rows": rows}
            print(key, rep["runs"][key]["mean_tok_s"], "match", rep["runs"][key]["all_match"],
                  [r["stats"].get("spare_hit", 0) for r in rows], flush=True)
            json.dump(rep, open(f"logs/spare_report_{time.strftime('%Y%m%d_%H%M')}.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), sys.argv[2])
