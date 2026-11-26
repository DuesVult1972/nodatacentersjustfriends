"""The page host's planner (mesh/static/planner.mjs) plans exactly like mesh/planner.py
(Decision #184): same layers per device, same host share, on random pools."""
import json
import random
import shutil
import subprocess
import unittest
from pathlib import Path

from mesh import planner as py

ROOT = Path(__file__).resolve().parent.parent
_UNUSED = """
import * as P from '%s';
const cases = JSON.parse(require_stdin());
function require_stdin() { return require('fs').readFileSync(0, 'utf8'); }
""".strip()


def run_js(cases):
    src = (f"import * as P from '{ROOT / 'mesh/static/planner.mjs'}';\n"
           "import { readFileSync } from 'node:fs';\n"
           "const cases = JSON.parse(readFileSync(0, 'utf8'));\n"
           "const out = cases.map((c) => { try {\n"
           "  if (c.fn === 'latency') return P.planLatency(c.devices, c.total, c.ms, c.max, c.min, c.slice);\n"
           "  if (c.fn === 'throughput') return P.planThroughput(c.devices, c.total, c.ms, c.max, c.min, c.head, c.slice);\n"
           "  if (c.fn === 'carries') return P.carriesLayers(c.devices, c.total);\n"
           "  if (c.fn === 'scout') return P.planScout(c.devices, c.total);\n"
           "  if (c.fn === 'min') return P.minLayers(c.total);\n"
           "} catch (e) { return { error: e instanceof P.PlanError ? 'plan' : String(e) }; } });\n"
           "process.stdout.write(JSON.stringify(out));\n")
    r = subprocess.run(["node", "--input-type=module", "-e", src], input=json.dumps(cases),
                       capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout)


def run_py(c):
    devs = [py.Device(d["name"], d["ms_per_layer"], d["max_layers"], d["round_trip_ms"]) for d in c["devices"]]
    try:
        if c["fn"] == "latency":
            p = py.plan_latency(devs, c["total"], c["ms"], c["max"], c["min"], c["slice"])
            return {"layers": p["layers"], "host_layers": p["mac_layers"], "ms_per_token": p["ms_per_token"]}
        if c["fn"] == "throughput":
            p = py.plan_throughput(devs, c["total"], c["ms"], c["max"], c["min"], c["head"], c["slice"])
            return {"layers": p["layers"], "host_layers": p["mac_layers"], "bottleneck_ms": p["bottleneck_ms"],
                    "ms_per_token": p["ms_per_token"]}
        if c["fn"] == "carries":
            return {k: bool(v) for k, v in py.carries_layers(devs, c["total"]).items()}
        if c["fn"] == "scout":
            p = py.plan_scout(devs, c["total"])
            return None if p is None else {"names": p["names"], "ranges": [list(r) for r in p["ranges"]],
                                           "ms_per_token": p["ms_per_token"]}
        if c["fn"] == "min":
            return py.min_layers(c["total"])
    except py.PlanError:
        return {"error": "plan"}


@unittest.skipUnless(shutil.which("node"), "node not installed")
class PlannerJsTest(unittest.TestCase):
    def test_same_plans_as_python(self):
        rng = random.Random(1126)
        cases = []
        for i in range(1500):
            total = rng.choice([28, 36, 48, 94, rng.randint(4, 60)])
            n = rng.randint(1, 7)
            devs = [{"name": f"d{j}", "ms_per_layer": round(rng.uniform(0.5, 40), rng.choice([0, 1, 2])),
                     "max_layers": rng.randint(0, total + 5), "round_trip_ms": round(rng.uniform(0, 120), 1)}
                    for j in range(n)]
            fn = ["latency", "throughput", "carries", "scout", "min"][i % 5]
            if fn == "throughput" and total > 50:
                total = rng.randint(4, 50)                   # keep the brute-force-ish search quick
            cases.append({"fn": fn, "devices": devs, "total": total, "ms": round(rng.uniform(0.5, 10), 2),
                          "max": rng.randint(1, total), "min": 1, "slice": rng.choice([1, 1, 2, 3]),
                          "head": rng.choice([5.0, 60.0])})
        js = run_js(cases)
        bad = 0
        for c, j in zip(cases, js):
            p = run_py(c)
            if c["fn"] == "carries":
                j = {k: bool(v) for k, v in j.items()}
            if isinstance(p, dict) and "ms_per_token" in p and isinstance(j, dict) and "ms_per_token" in j:
                ok = (p.get("layers") == j.get("layers") and p.get("host_layers") == j.get("host_layers")
                      and p.get("names") == j.get("names") and p.get("ranges") == j.get("ranges")
                      and abs(p["ms_per_token"] - j["ms_per_token"]) < 0.11)
            else:
                ok = p == j
            if not ok:
                bad += 1
                if bad <= 3:
                    print("DIFF", c["fn"], json.dumps(c)[:300], "\n py", p, "\n js", j)
        self.assertEqual(bad, 0, f"{bad} of {len(cases)} plans differ")


if __name__ == "__main__":
    unittest.main()
