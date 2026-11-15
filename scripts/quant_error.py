"""Single-layer int8 vs fp32 comparison for the Swift worker."""
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh.protocol import connect, hello  # noqa: E402
from mesh.qwen3 import BlockRunner, load_blocks, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "models/Qwen3-0.6B"
cfg, _ = load_config(MODEL)
LAYERS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
START = 13
END = START + LAYERS
blocks = load_blocks(MODEL, cfg, START, END, dtype=torch.float32)
runner = BlockRunner(cfg, blocks, START, device="cpu")
x = torch.from_numpy((np.random.default_rng(5).standard_normal((1, cfg.hidden)) * 0.5).astype(np.float32))
with torch.no_grad():
    expected = runner.forward("s", 0, x).numpy()


def run(quant):
    token = secrets.token_urlsafe(24)
    ready = Path(f"/tmp/q-{quant}.json")
    ready.unlink(missing_ok=True)
    cmd = [str(ROOT / "swift/build/meshworker-swift"), "--model", MODEL,
           "--layers", f"{START}:{END}", "--port", "0", "--token", token,
           "--name", f"q-{quant}", "--ready-file", str(ready)]
    if quant == "int8":
        cmd += ["--quantize", "int8"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 120
    while not ready.exists():
        if proc.poll() is not None:
            raise SystemExit(proc.stderr.read())
        if time.time() > deadline:
            raise SystemExit("timeout")
        time.sleep(0.05)
    port = json.loads(ready.read_text())["port"]
    conn = connect("127.0.0.1", port)
    hello(conn, token)
    times = []
    for _ in range(6):
        begin = time.perf_counter()
        _, payload = conn.request({"op": "forward", "session": "s", "start": 0, "n": 1,
                                   "token": token}, x.numpy().tobytes())
        times.append((time.perf_counter() - begin) * 1000)
        conn.request({"op": "reset", "session": "s", "token": token})
    conn.close()
    proc.terminate()
    proc.wait(timeout=10)
    got = np.frombuffer(payload, dtype="<f4").reshape(1, cfg.hidden)
    peak = float(np.abs(expected).max())
    return float(np.abs(got - expected).max()), peak, float(np.median(times[2:]))


for quant in ("fp32", "int8"):
    diff, peak, ms = run(quant)
    print(f"{quant:5s} layers={LAYERS} max_abs={diff:.4f} "
          f"relative={diff/peak*100:.2f}% median={ms:.2f} ms")
