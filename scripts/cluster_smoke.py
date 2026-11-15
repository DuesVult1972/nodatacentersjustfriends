"""Two-machine smoke test for the cluster file: doctor + chat."""
import json
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "models/Qwen3-0.6B"
TOKEN = secrets.token_urlsafe(24)

# A remote worker holding layers 13..28 (as a friend's PC would), started by hand.
ready = Path(tempfile.mkstemp(suffix=".json")[1])
ready.unlink()
worker = subprocess.Popen(
    [sys.executable, "-m", "mesh.worker", "--model", MODEL, "--layers", "13:28",
     "--device", "cpu", "--threads", "4", "--name", "friend-pc", "--host", "127.0.0.1",
     "--port", "0", "--token", TOKEN, "--model-id", "qwen3-0.6b",
     "--ready-file", str(ready)],
    cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
try:
    deadline = time.time() + 120
    while not ready.exists():
        if worker.poll() is not None:
            raise SystemExit("worker died:\n" + worker.stdout.read())
        if time.time() > deadline:
            raise SystemExit("worker did not start")
        time.sleep(0.05)
    port = json.loads(ready.read_text())["port"]

    cluster = {
        "model_id": "qwen3-0.6b",
        "model_path": MODEL,
        "dtype": "float32",
        "coordinator_device": "mps",
        "nodes": [
            {"name": "mac", "local": True, "device": "mps", "layers": [0, 13],
             "weight": 2.0, "memory_gb": 12},
            {"name": "friend-pc", "host": "127.0.0.1", "port": port, "token": TOKEN,
             "weight": 3.0, "memory_gb": 20, "latency_ms": 0},
        ],
    }
    path = Path("/tmp/mesh-cluster.json")
    path.write_text(json.dumps(cluster, indent=2))

    print("=== doctor ===")
    doctor = subprocess.run(
        [sys.executable, "-m", "mesh.cli", "doctor", "--nodes", str(path)],
        cwd=str(ROOT), text=True, capture_output=True,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    print(doctor.stdout[-2000:])
    if doctor.stderr.strip():
        print("stderr:", doctor.stderr[-800:])

    print("=== chat ===")
    chat = subprocess.run(
        [sys.executable, "-m", "mesh.cli", "chat", "--nodes", str(path),
         "--prompt", "Name two primary colours.", "--max-tokens", "12"],
        cwd=str(ROOT), text=True, capture_output=True,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    print(chat.stdout[-1200:])
    if chat.stderr.strip():
        print("stderr:", chat.stderr[-800:])
finally:
    worker.terminate()
    worker.wait(timeout=10)
    ready.unlink(missing_ok=True)
