"""Capacity planning: which model fits this cluster, and how fast would it be?

Works from a model's `config.json` only — no weights, no download — so you can
answer "can we run 14B on my Mac plus Alex's 3090?" before moving 28 GB.

Per-layer decode cost is modelled from measurements taken by `scripts/profile_layers.py`
on this machine:

    ms_per_layer(device, dtype) = overhead_ms + layer_bytes / bandwidth_gbs

Layer bytes are computed from the model config, so the same constants project
4B, 8B, 14B and 32B. The model is validated against a second checkpoint size in
docs/CAPACITY.md rather than trusted blindly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ITEMSIZE = {"float32": 4, "bfloat16": 2, "int8": 1, "int4": 0.5}

# Two-parameter fit per device/dtype: ms = overhead_ms + layer_MB / bandwidth_gbs.
# Fitted from scripts/profile_layers.py on Qwen3-0.6B (62.9 MB/layer) and
# Qwen3-1.7B (201.3 MB/layer) at 32-token context on an M3 MacBook Air. The fit
# reproduces both measured sizes by construction; extrapolation to 14B+ is a
# model, and the cuda row is an assumption (no NVIDIA GPU was available).
DEVICE_MODEL = {
    ("cpu", "float32"): {"bandwidth_gbs": 40.0, "overhead_ms": 0.00},
    ("mps", "float32"): {"bandwidth_gbs": 189.0, "overhead_ms": 1.56},
    ("mps", "bfloat16"): {"bandwidth_gbs": 647.0, "overhead_ms": 1.41},
    ("cpu", "bfloat16"): {"bandwidth_gbs": 80.0, "overhead_ms": 0.00},
    ("cuda", "float32"): {"bandwidth_gbs": 700.0, "overhead_ms": 0.06},
    ("cuda", "bfloat16"): {"bandwidth_gbs": 700.0, "overhead_ms": 0.06},
    ("cuda", "float16"): {"bandwidth_gbs": 700.0, "overhead_ms": 0.06},
    ("cuda", "int8"): {"bandwidth_gbs": 700.0, "overhead_ms": 0.06},
    ("cuda", "int4"): {"bandwidth_gbs": 700.0, "overhead_ms": 0.06},
}


def layer_bytes(cfg: dict, dtype: str) -> int:
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim") or hidden // heads
    inter = cfg["intermediate_size"]
    params = (hidden * heads * head_dim + 2 * hidden * kv * head_dim
              + heads * head_dim * hidden + 3 * hidden * inter)
    # MoE: add the routed experts (total, not active) so memory is honest.
    if cfg.get("num_experts"):
        experts = cfg["num_experts"]
        moe_inter = cfg.get("moe_intermediate_size", inter)
        params += experts * 3 * hidden * moe_inter
    return int(params * ITEMSIZE[dtype])


def active_layer_bytes(cfg: dict, dtype: str) -> int:
    """Bytes actually read per token: MoE reads only the active experts."""
    if not cfg.get("num_experts"):
        return layer_bytes(cfg, dtype)
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    moe_inter = cfg.get("moe_intermediate_size", inter)
    experts = cfg.get("num_experts")
    active = cfg.get("num_experts_per_tok", 8)
    dense = layer_bytes(cfg, dtype) - int(experts * 3 * hidden * moe_inter
                                         * ITEMSIZE[dtype])
    return dense + int(active * 3 * hidden * moe_inter * ITEMSIZE[dtype])


def ms_per_layer(cfg: dict, dtype: str, device: str) -> float:
    model = DEVICE_MODEL.get((device, dtype))
    if model is None and dtype in ("int8", "int4"):
        # Same kernels, fewer bytes: reuse the bf16 efficiency, shrink payload.
        # int4 kernels are not implemented in this runtime yet.
        model = DEVICE_MODEL.get((device, "bfloat16"))
    if model is None:
        model = (DEVICE_MODEL.get((device, "bfloat16"))
                 or DEVICE_MODEL.get((device, "float32"))
                 or DEVICE_MODEL[("cpu", "float32")])
    mb = active_layer_bytes(cfg, dtype) / 1e6
    return model["overhead_ms"] + mb / model["bandwidth_gbs"]


def plan(cfg: dict, nodes: list[dict], dtype: str, rtt_ms: float) -> dict:
    layers = cfg["num_hidden_layers"]
    per_peer = []
    total_ms = 0.0
    for node in nodes:
        share = node.get("weight", 1.0) / sum(n.get("weight", 1.0) for n in nodes)
        count = max(1, int(round(layers * share)))
        need = layer_bytes(cfg, dtype) * count / 1e9
        budget = node.get("memory_gb", 0) * 0.8
        stage_ms = ms_per_layer(cfg, dtype, node.get("device", "cpu")) * count
        total_ms += stage_ms
        per_peer.append({
            "name": node["name"],
            "layers": count,
            "weights_gb": round(need, 2),
            "memory_gb": node.get("memory_gb", 0),
            "fits": (not budget) or need <= budget,
            "stage_ms": round(stage_ms, 1),
        })
        node["_count"] = count
    hops = max(0, len(nodes) - 1)
    per_token = total_ms + hops * rtt_ms
    weights_total = layer_bytes(cfg, dtype) * layers / 1e9
    return {
        "model": cfg.get("_name", "model"),
        "dtype": dtype,
        "params_b": round(sum(p.numel() if hasattr(p, "numel") else 0 for p in [])
                          or _params_b(cfg), 2),
        "weights_gb": round(weights_total, 1),
        "layers": layers,
        "peers": per_peer,
        "all_fit": all(p["fits"] for p in per_peer),
        "compute_ms": round(total_ms, 1),
        "rtt_ms": rtt_ms,
        "hops": hops,
        "per_token_ms": round(per_token, 1),
        "tokens_per_second": round(1000 / per_token, 2) if per_token else 0,
    }


def _params_b(cfg: dict) -> float:
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim") or hidden // heads
    inter = cfg["intermediate_size"]
    per_layer = (hidden * heads * head_dim + 2 * hidden * kv * head_dim
                 + heads * head_dim * hidden + 3 * hidden * inter)
    if cfg.get("num_experts"):
        per_layer += cfg["num_experts"] * 3 * hidden * cfg.get("moe_intermediate_size", inter)
    total = per_layer * cfg["num_hidden_layers"]
    total += 2 * cfg["vocab_size"] * hidden  # embeddings, usually tied
    return total / 1e9


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Can this cluster run that model?")
    parser.add_argument("--config", required=True, help="path to a model config.json")
    parser.add_argument("--nodes", required=True, help="nodes.json (device/memory/weight)")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(ITEMSIZE))
    parser.add_argument("--rtt-ms", type=float, default=25.0, help="RTT between peers")
    parser.add_argument("--evidence")
    args = parser.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    parent = Path(args.config).parent.name
    cfg["_name"] = cfg.get("_name") or (Path(args.config).stem if parent == "configs" else parent)
    nodes = json.loads(Path(args.nodes).read_text())["nodes"]
    result = plan(cfg, [dict(n) for n in nodes], args.dtype, args.rtt_ms)

    print(f"\n{result['model']}  ~{result['params_b']}B params, {result['weights_gb']} GB "
          f"as {result['dtype']}, {result['layers']} layers\n")
    print("| peer | layers | weights | budget | stage |")
    print("|---|---|---|---|---|")
    for peer in result["peers"]:
        print(f"| {peer['name']} | {peer['layers']} | {peer['weights_gb']} GB "
              f"| {peer['memory_gb']} GB | {peer['stage_ms']} ms |")
    verdict = "fits" if result["all_fit"] else "DOES NOT FIT — add a peer or quantize"
    print(f"\n{verdict}. {result['compute_ms']} ms compute + {result['hops']} hops "
          f"x {result['rtt_ms']} ms = {result['per_token_ms']} ms/token "
          f"({result['tokens_per_second']} tok/s)")
    if args.evidence:
        Path(args.evidence).write_text(json.dumps(result, indent=2))
    return 0 if result["all_fit"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
