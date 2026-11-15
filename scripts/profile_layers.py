"""Measures per-layer decode cost, to calibrate the capacity planner.

    python scripts/profile_layers.py models/Qwen3-0.6B models/Qwen3-1.7B

For each model/device/dtype combination: loads every layer, runs decode steps at a
fixed context, and reports ms per layer plus the effective bandwidth implied by
the layer's weight bytes. Fitting these numbers gives `DEVICE_MODEL` in
mesh/capacity.py, which is what turns a config.json into a tok/s projection.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh.qwen3 import BlockRunner, load_blocks, load_config, load_edges  # noqa: E402

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def measure(model: str, device: str, dtype_name: str, context: int = 32,
            steps: int = 6) -> dict:
    cfg, _ = load_config(model)
    dtype = DTYPES[dtype_name]
    dev = torch.device(device)
    blocks = load_blocks(model, cfg, 0, cfg.layers, dtype=dtype, device=dev)
    runner = BlockRunner(cfg, blocks, 0, device=dev, dtype=dtype, max_context=context + 8)
    embed, _, _ = load_edges(model, cfg, dtype=torch.float32, device=dev)
    token = torch.tensor([7], device=dev)
    x = embed[token].reshape(1, -1).to(dtype)
    with torch.no_grad():
        runner.forward("warm", 0, x)
        timings = []
        for position in range(1, 1 + steps):
            begin = time.perf_counter()
            out = runner.forward("warm", position, x)
            if dev.type == "mps":
                torch.mps.synchronize()
            timings.append((time.perf_counter() - begin) * 1000)
    per_layer = min(timings[1:] or timings) / cfg.layers
    bytes_per_layer = cfg.bytes_per_layer(4 if dtype_name == "float32" else 2)
    return {
        "model": Path(model).name,
        "device": device,
        "dtype": dtype_name,
        "layers": cfg.layers,
        "ms_per_layer": round(per_layer, 3),
        "layer_mb": round(bytes_per_layer / 1e6, 1),
        "implied_bandwidth_gbs": round(bytes_per_layer / (per_layer * 1e6), 2),
    }


def main() -> int:
    models = sys.argv[1:] or ["models/Qwen3-0.6B"]
    rows = []
    for model in models:
        combos = [("cpu", "float32"), ("mps", "float32")]
        if torch.backends.mps.is_available():
            combos.append(("mps", "bfloat16"))
        for device, dtype_name in combos:
            try:
                row = measure(model, device, dtype_name)
            except Exception as exc:  # noqa: BLE001 - report and continue
                row = {"model": Path(model).name, "device": device,
                       "dtype": dtype_name, "error": str(exc)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/layer-profile.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
