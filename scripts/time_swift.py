"""Steady-state timing of the Swift worker as KV depth grows (no other GPU work)."""
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh.protocol import connect, hello  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "models/Qwen3-0.6B"
token = secrets.token_urlsafe(24)
ready = Path("/tmp/swift-timing.json")
ready.unlink(missing_ok=True)
proc = subprocess.Popen(
    [str(ROOT / "swift/build/meshworker-swift"), "--model", MODEL, "--layers", "13:21",
     "--port", "0", "--token", token, "--name", "timing", "--ready-file", str(ready)],
    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
deadline = time.time() + 120
while not ready.exists():
    if proc.poll() is not None:
        raise SystemExit("worker died: " + proc.stderr.read())
    if time.time() > deadline:
        raise SystemExit("timeout")
    time.sleep(0.05)
port = json.loads(ready.read_text())["port"]
conn = connect("127.0.0.1", port)
hello(conn, token)
rng = np.random.default_rng(0)
x = (rng.standard_normal((1, 1024)) * 0.5).astype(np.float32)
timings = []
for position in range(48):
    begin = time.perf_counter()
    conn.request({"op": "forward", "session": "t", "start": position, "n": 1,
                  "token": token}, x.tobytes())
    timings.append((time.perf_counter() - begin) * 1000)
conn.close()
proc.terminate()
proc.wait(timeout=10)
print("first 5:", [round(v, 1) for v in timings[:5]])
print("last 5 :", [round(v, 1) for v in timings[-5:]])
print("median 10-40:", round(float(np.median(timings[10:40])), 2), "ms/token (8 layers)")
