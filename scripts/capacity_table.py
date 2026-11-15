"""Prints the capacity table used in docs/CAPACITY.md.

Projections come from mesh/capacity.py, whose constants are fitted to measured
per-layer costs on this machine (cuda rows are assumptions — no NVIDIA GPU here).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh.capacity import plan  # noqa: E402

MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Qwen3-30B-A3B",
          "Qwen3-235B-A22B"]

CONFIGS = {
    "mac only": [{"name": "mac", "device": "mps", "memory_gb": 12, "weight": 1}],
    "mac + 1 PC": [{"name": "mac", "device": "mps", "memory_gb": 12, "weight": 2},
                   {"name": "pc1", "device": "cuda", "memory_gb": 22, "weight": 3}],
    "mac + 2 PCs": [{"name": "mac", "device": "mps", "memory_gb": 12, "weight": 1.5},
                    {"name": "pc1", "device": "cuda", "memory_gb": 22, "weight": 2.5},
                    {"name": "pc2", "device": "cuda", "memory_gb": 22, "weight": 2.5}],
}


def main() -> int:
    rows = []
    for model in MODELS:
        cfg = json.loads(Path(f"configs/{model}.json").read_text())
        cfg["_name"] = model
        for dtype in ("bfloat16", "int4"):
            for name, nodes in CONFIGS.items():
                result = plan(cfg, [dict(n) for n in nodes], dtype, rtt_ms=25.0)
                rows.append({"model": model, "dtype": dtype, "config": name, **result})
                print(f"{model:16s} {dtype:8s} {name:12s} "
                      f"{result['weights_gb']:6.1f} GB  "
                      f"{'fits' if result['all_fit'] else 'NO FIT':7s} "
                      f"{result['compute_ms']:7.1f} ms  "
                      f"{result['tokens_per_second']:6.2f} tok/s")
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/capacity.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
