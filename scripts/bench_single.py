"""Single-device baselines so distributed numbers can be judged honestly."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh.qwen3 import BlockRunner, load_blocks, load_config, load_edges, resolve_device


def measure(device: str, tokens: int = 12) -> dict:
    model = "models/Qwen3-0.6B"
    cfg, _ = load_config(model)
    dev = resolve_device(device)
    begin = time.perf_counter()
    blocks = load_blocks(model, cfg, 0, cfg.layers, dtype=torch.float32, device=dev)
    runner = BlockRunner(cfg, blocks, 0, device=dev)
    embed, norm, head = load_edges(model, cfg, dtype=torch.float32, device=dev)
    load_ms = (time.perf_counter() - begin) * 1000
    hidden = embed[torch.tensor([785])].to(dev)
    with torch.no_grad():
        for _ in range(2):  # warm-up
            runner.reset("w")
            runner.forward("w", 0, hidden)
        timings = []
        for _ in range(tokens):
            runner.reset("s")
            start = time.perf_counter()
            out = runner.forward("s", 0, hidden)
            torch.mps.synchronize() if dev.type == "mps" else None
            timings.append((time.perf_counter() - start) * 1000)
            hidden = out
    mean = sum(timings) / len(timings)
    return {"device": device, "torch_device": str(dev), "layers": cfg.layers,
            "load_ms": round(load_ms, 1),
            "mean_token_ms": round(mean, 3),
            "tokens_per_second": round(1000 / mean, 2),
            "min_ms": round(min(timings), 3), "max_ms": round(max(timings), 3)}


def main() -> int:
    results = []
    for device in [d for d in sys.argv[1:]] or ["cpu", "mps"]:
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        result = measure(device)
        print(json.dumps(result), flush=True)
        results.append(result)
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/bench-single.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
