"""Parity harness for the browser block: compares the GPU result to torch.

Two references, so a failure tells you *which* thing is wrong:

* `quantized` — torch running the exact int8 weights the browser received
  (dequantised). Catches kernel bugs.
* `float32`   — torch running the original fp32 weights. Adds the error the
  quantisation itself introduces.

The input vector is fixed by a seed, so a run is reproducible.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .qwen3 import BlockRunner, load_blocks, load_config
from .shard import LAYER_TENSORS, dequantize_q4, get_shard, quantize_q4, quantize_rows

CASE_SEED = 20261115


def case_vector(hidden: int) -> np.ndarray:
    rng = np.random.default_rng(CASE_SEED)
    return (rng.standard_normal(hidden) * 0.5).astype(np.float32)


def dequantized_blocks(model_dir: str, start: int, end: int,
                       dtype=torch.float32, device: str = "cpu",
                       int8: bool = False, bits: int = 8, q4mac: bool = False) -> list[dict]:
    """torch blocks whose weights are exactly the int8 values the GPU got.

    Built one tensor at a time and stored in `dtype` straight away. (This used
    to also load every layer at full precision and never use it: ~10 GB wasted
    for the Mac's share of a 4B model.)
    """
    from .qwen3 import ShardReader

    reader = ShardReader(model_dir)
    from .qwen3 import load_config
    cfg, _ = load_config(model_dir)
    if cfg.experts:
        return _moe_blocks(reader, cfg, start, end, dtype, device, bits, q4mac)
    blocks = []
    for offset, layer in enumerate(range(start, end)):
        block = {}
        for key in LAYER_TENSORS:
            name = {
                "in_norm": f"model.layers.{layer}.input_layernorm.weight",
                "post_norm": f"model.layers.{layer}.post_attention_layernorm.weight",
                "q_norm": f"model.layers.{layer}.self_attn.q_norm.weight",
                "k_norm": f"model.layers.{layer}.self_attn.k_norm.weight",
            }.get(key)
            if name is None:
                name = {
                    "q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight",
                    "v": "self_attn.v_proj.weight", "o": "self_attn.o_proj.weight",
                    "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
                    "down": "mlp.down_proj.weight",
                }[key]
                name = f"model.layers.{layer}." + name
            original = reader.get(name).numpy()
            if key in ("q", "k", "v", "o", "gate", "up", "down"):
                if q4mac:          # Q4 on the Mac GPU, packed int4 kernel
                    from .qwen3 import Int4Weight

                    packed, scale = quantize_q4(original)
                    block[key] = Int4Weight(torch.from_numpy(packed),
                                            torch.from_numpy(scale), device)
                    continue
                if bits == 4:      # the exact Q4 weights the devices get
                    deq = dequantize_q4(*quantize_q4(original))
                    block[key] = torch.from_numpy(np.ascontiguousarray(deq.T)).to(
                        device=device, dtype=dtype)
                    del deq
                    continue
                q, scale = quantize_rows(original)
                if int8:
                    from .qwen3 import Int8Weight

                    block[key] = Int8Weight(
                        torch.from_numpy(np.ascontiguousarray(q.T)).to(device=device),
                        torch.from_numpy(scale).to(device=device, dtype=dtype))
                    del q
                    continue
                deq = (q.astype(np.float32) * scale[:, None])   # [out, in]
                # BlockRunner multiplies x @ W with W as [in, out]
                # Straight to the target device: building the whole share in RAM and
                # then copying it to the GPU held it twice (crashed the 4B run).
                block[key] = torch.from_numpy(np.ascontiguousarray(deq.T)).to(
                    device=device, dtype=dtype)
                del deq, q
            else:
                block[key] = torch.from_numpy(original.astype(np.float32).copy()).to(
                    device=device, dtype=dtype)
        blocks.append(block)
    return blocks


def _moe_blocks(reader, cfg, start, end, dtype, device, bits, q4mac) -> list[dict]:
    """Mixture-of-experts layers with exactly the 4-bit values the devices get
    (shard.q4_of: copied from an int4 checkpoint, else quantised the same way).
    q4mac: each expert matrix stays packed (Int4Weight) -- 128 experts per layer
    would not fit in float16."""
    from .qwen3 import Int4Weight
    from .shard import dequantize_q4, q4_of

    def proj(name):
        packed, scale = q4_of(reader, name)
        if q4mac:
            return Int4Weight(torch.from_numpy(packed), torch.from_numpy(scale), device)
        deq = dequantize_q4(packed, scale)
        return torch.from_numpy(np.ascontiguousarray(deq.T)).to(device=device, dtype=dtype)

    blocks = []
    for layer in range(start, end):
        p = f"model.layers.{layer}."
        block = {k: proj(p + f"self_attn.{k}_proj.weight") for k in ("q", "k", "v", "o")}
        for key, name in (("in_norm", "input_layernorm"), ("post_norm", "post_attention_layernorm"),
                          ("q_norm", "self_attn.q_norm"), ("k_norm", "self_attn.k_norm")):
            block[key] = reader.get(p + name + ".weight").to(device=device, dtype=dtype)
        block["router"] = reader.get(p + "mlp.gate.weight").t().contiguous().to(device=device, dtype=dtype)
        if q4mac:      # packed 4-bit per expert, gate+up fused into one matrix
            ex = []
            for e in range(cfg.experts):
                pg, sg = q4_of(reader, f"{p}mlp.experts.{e}.gate_proj.weight")
                pu, su = q4_of(reader, f"{p}mlp.experts.{e}.up_proj.weight")
                pd, sd = q4_of(reader, f"{p}mlp.experts.{e}.down_proj.weight")
                ex.append((Int4Weight(torch.from_numpy(np.concatenate([pg, pu])),
                                      torch.from_numpy(np.concatenate([sg, su])), device),
                           Int4Weight(torch.from_numpy(pd), torch.from_numpy(sd), device)))
            block["experts_fused"] = ex
        else:
            block["experts"] = [tuple(proj(f"{p}mlp.experts.{e}.{nm}_proj.weight")
                                      for nm in ("gate", "up", "down")) for e in range(cfg.experts)]
        blocks.append(block)
    return blocks


def expected(model_dir: str, start: int, end: int, kind: str,
             rows: int = 1) -> np.ndarray:
    cfg, _ = load_config(model_dir)
    if kind == "quantized":
        blocks = dequantized_blocks(model_dir, start, end)
    elif kind == "float32":
        blocks = load_blocks(model_dir, cfg, start, end, dtype=torch.float32)
    else:
        raise ValueError(kind)
    runner = BlockRunner(cfg, blocks, start, device="cpu")
    vector = case_vector(cfg.hidden)
    x = torch.from_numpy(np.tile(vector, (rows, 1)).copy())
    with torch.no_grad():
        # prefill semantics: rows are positions 0..rows-1, causal
        return runner.forward("case", 0, x).numpy().reshape(-1)


def compare(model_dir: str, start: int, end: int, got: np.ndarray,
            rows: int = 1) -> dict:
    result = {"start": start, "end": end, "rows": rows}
    for kind in ("quantized", "float32"):
        want = expected(model_dir, start, end, kind, rows=rows)[-got.size:]
        diff = got - want
        denom = float(np.linalg.norm(want)) or 1.0
        cosine = float(np.dot(got, want) / (np.linalg.norm(got) * denom))
        result[kind] = {
            "max_abs": float(np.abs(diff).max()),
            "relative_l2": float(np.linalg.norm(diff) / denom),
            "cosine": cosine if np.isfinite(cosine) else None,
            "output_norm": float(np.linalg.norm(got)),
        }
    return result


def run_report(model_dir: str, payload: dict, out_path: Path) -> dict:
    start = int(payload.get("start", 0))
    end = int(payload.get("end", 1))
    output = payload.get("output")
    got = np.asarray(output, dtype=np.float32)
    cfg, _ = load_config(model_dir)
    if got.shape != (cfg.hidden,):
        raise ValueError(f"expected {cfg.hidden} values, got {got.shape}")
    report = compare(model_dir, start, end, got)
    report["ms_per_token"] = payload.get("ms")
    report["browser"] = payload.get("ua")
    report["error"] = payload.get("error")
    report["outputNorm"] = payload.get("outputNorm")
    report["console"] = payload.get("console")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
