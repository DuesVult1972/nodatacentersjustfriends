"""Throughput versus injected RTT, with and without speculative verification.

Rebuilds the pipeline for each latency so the delay applies to every remote hop.
Writes evidence/latency-matrix.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesh.cli import make_pipeline  # noqa: E402
from mesh.coordinator import Coordinator, plan_layers  # noqa: E402
from mesh.qwen3 import load_config  # noqa: E402

MODEL = "models/Qwen3-0.6B"
PROMPT = "Write two sentences about mountains and rivers."
TOKENS = 24
DRAFT_LAYERS = 24
K = 4


def run(latency_ms: float, speculate: bool) -> dict:
    cfg, _ = load_config(MODEL)
    ranges = plan_layers(cfg, [2, 1.2, 1])
    splits = {name: ranges[i] for i, name in enumerate(("mac", "iphone", "ipad"))}
    _, pipeline, processes = make_pipeline(MODEL, splits, local="mac",
                                           device_local="mps", latency_ms=latency_ms)
    try:
        coordinator = Coordinator(MODEL, pipeline, device="mps",
                                  draft_layers=DRAFT_LAYERS if speculate else 0)
        ids = coordinator.chat_ids(PROMPT)
        begin = time.perf_counter()
        result = coordinator.generate_ids(
            ids, max_tokens=TOKENS, temperature=0.0,
            speculate_k=K if speculate else 0)
        wall = (time.perf_counter() - begin) * 1000
        return {
            "latency_ms_per_hop": latency_ms,
            "mode": "speculative" if speculate else "baseline",
            "tokens": len(result.tokens) - len(ids),
            "wall_ms": round(wall, 1),
            "decode_ms": round(result.decode_ms, 1),
            "tokens_per_second": round((len(result.tokens) - len(ids)) / (wall / 1000), 2),
            "speculation": result.speculation,
            "text": result.text,
        }
    finally:
        for proc in processes:
            proc.stop()
        pipeline.close()


def main() -> int:
    rows = []
    for latency in (0.0, 25.0, 50.0, 150.0):
        for speculate in (False, True):
            row = run(latency, speculate)
            rows.append(row)
            print(json.dumps(row), flush=True)
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/latency-matrix.json").write_text(json.dumps(rows, indent=2))
    print("\n| RTT/hop | baseline tok/s | speculative tok/s | acceptance | speedup |")
    print("|---|---|---|---|---|")
    for latency in (0.0, 25.0, 50.0, 150.0):
        base = next(r for r in rows if r["latency_ms_per_hop"] == latency and r["mode"] == "baseline")
        spec = next(r for r in rows if r["latency_ms_per_hop"] == latency and r["mode"] == "speculative")
        rate = spec["speculation"].get("acceptance_rate", 0.0)
        print(f"| {latency:.0f} ms | {base['tokens_per_second']} | {spec['tokens_per_second']} "
              f"| {rate*100:.0f}% | {spec['tokens_per_second']/base['tokens_per_second']:.2f}x |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
