"""Parity check: Swift/Metal worker vs the Python block runner on real weights."""
import json
import os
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

MODEL = "models/Qwen3-0.6B"
ROOT = Path(__file__).resolve().parent.parent
START, END = 13, 21
TOKEN = secrets.token_urlsafe(24)


def start_worker():
    ready = Path("/tmp/swift-worker-ready.json")
    if ready.exists():
        ready.unlink()
    proc = subprocess.Popen(
        [str(ROOT / "swift/build/meshworker-swift"), "--model", MODEL,
         "--layers", f"{START}:{END}", "--port", "0", "--token", TOKEN,
         "--name", "swift-metal", "--ready-file", str(ready)]
        + (["--quantize", "int8"] if os.environ.get("QUANT") == "int8" else []),
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        if ready.exists():
            port = json.loads(ready.read_text())["port"]
            line = proc.stdout.readline()
            print("worker:", line.strip())
            return proc, port
        if proc.poll() is not None:
            raise RuntimeError("swift worker died:\n" + proc.stderr.read())
        time.sleep(0.05)
    raise RuntimeError("swift worker did not start")


def main():
    cfg, _ = load_config(MODEL)
    blocks = load_blocks(MODEL, cfg, START, END, dtype=torch.float32, device="cpu")
    runner = BlockRunner(cfg, blocks, START, device="cpu")
    proc, port = start_worker()
    try:
        conn = connect("127.0.0.1", port)
        info = hello(conn, TOKEN)
        print("hello:", {k: info[k] for k in ("name", "layers", "device", "gpu", "dtype")})

        rng = np.random.default_rng(7)
        worst = 0.0
        position = 0
        for batch in (1, 1, 3, 1):
            x = (rng.standard_normal((batch, cfg.hidden)) * 0.5).astype(np.float32)
            with torch.no_grad():
                expected = runner.forward("s", position, torch.from_numpy(x)).numpy()
            reply, payload = conn.request(
                {"op": "forward", "session": "s", "start": position, "n": batch,
                 "dtype": "f4", "token": TOKEN}, x.tobytes())
            got = np.frombuffer(payload, dtype="<f4").reshape(batch, cfg.hidden)
            diff = float(np.abs(got - expected).max())
            rel = float((np.abs(got - expected) / (np.abs(expected) + 1e-6)).max())
            scale = float(np.abs(expected).max())
            worst = max(worst, diff)
            print(f"batch={batch} pos={position} ms={reply['ms']:.2f} "
                  f"max_abs={diff:.3e} rel={rel:.3e} scale={scale:.2f}")
            position += batch

        # A shape error must be rejected, not silently accepted.
        try:
            conn.request({"op": "forward", "session": "s", "start": position, "n": 1,
                          "dtype": "f4", "token": TOKEN}, b"\x00" * 16)
            print("ERROR: bad payload accepted")
            return 1
        except RuntimeError as exc:
            print("rejected bad payload:", exc)

        reply, _ = conn.request({"op": "stats", "session": "-", "token": TOKEN})
        print("stats:", json.dumps(reply["stats"]))
        conn.close()
        print(f"worst absolute difference: {worst:.3e}")
        return 0 if worst < 5e-3 else 1
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
