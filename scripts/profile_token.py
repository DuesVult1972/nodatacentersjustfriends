"""Where does the per-token time go? Times coordinator stages separately."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh.cli import make_pipeline  # noqa: E402
from mesh.coordinator import Coordinator, plan_layers  # noqa: E402
from mesh.qwen3 import load_config  # noqa: E402

MODEL = "models/Qwen3-0.6B"
cfg, _ = load_config(MODEL)
ranges = plan_layers(cfg, [2, 1.2, 1])
splits = {name: ranges[i] for i, name in enumerate(("mac", "iphone", "ipad"))}
_, pipeline, processes = make_pipeline(MODEL, splits, local="mac", device_local="mps",
                                       native={"iphone"})
try:
    coordinator = Coordinator(MODEL, pipeline, device="mps")
    ids = coordinator.chat_ids("In one sentence, what is a transformer?")
    session = "profile"
    x = coordinator.embed[torch.tensor(ids)].to(coordinator.dtype)
    start = time.perf_counter()
    hidden = pipeline.forward(session, 0, x)
    if coordinator.device.type == "mps":
        torch.mps.synchronize()
    prefill = (time.perf_counter() - start) * 1000

    buckets = {"logits": 0.0, "sample": 0.0, "embed": 0.0, "pipeline": 0.0}
    position = len(ids)
    logits = coordinator.logits(hidden[-1])
    for _ in range(8):
        begin = time.perf_counter()
        token = int(torch.argmax(logits).item())
        if coordinator.device.type == "mps":
            torch.mps.synchronize()
        buckets["sample"] += (time.perf_counter() - begin) * 1000

        begin = time.perf_counter()
        x = coordinator.embed[token].reshape(1, -1).to(coordinator.dtype)
        buckets["embed"] += (time.perf_counter() - begin) * 1000

        begin = time.perf_counter()
        hidden = pipeline.forward(session, position, x)
        buckets["pipeline"] += (time.perf_counter() - begin) * 1000

        begin = time.perf_counter()
        logits = coordinator.logits(hidden[-1])
        if coordinator.device.type == "mps":
            torch.mps.synchronize()
        buckets["logits"] += (time.perf_counter() - begin) * 1000
        position += 1

    print(f"prefill (n={len(ids)}): {prefill:.1f} ms")
    for key, value in buckets.items():
        print(f"{key:9s} {value/8:7.2f} ms/token")
    print(f"total     {sum(buckets.values())/8:7.2f} ms/token")
finally:
    for proc in processes:
        proc.stop()
    pipeline.close()
