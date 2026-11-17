"""int8 weight shards for browser workers.

A shard is a contiguous layer range quantised to int8 with one scale per output
row — the same scheme the Swift/Metal worker uses, so results are comparable.
Weights keep the safetensors layout `[out, in]`, which is what a matvec kernel
wants; there is no transpose here (the Python block runner transposes, the GPU
does not).

Wire format:
  manifest = {"model": ..., "start": a, "end": b, "hidden": h, ...,
              "tensors": [{"key", "rows", "cols", "quant": "int8"|"f32",
                           "weight_offset", "scale_offset", "nbytes"}, ...]}
  blob     = concatenation of packed int8 weights (4 per u32, little endian) and
             float32 scales, in the order the manifest describes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np

from .qwen3 import PROJ_KEYS, Qwen3Config, ShardReader, load_config

# key order matters: the browser allocates buffers in this order
LAYER_TENSORS = ("q", "k", "v", "o", "gate", "up", "down",
                 "in_norm", "post_norm", "q_norm", "k_norm")


def tensor_names(layer: int) -> dict[str, str]:
    p = f"model.layers.{layer}."
    a = p + "self_attn."
    m = p + "mlp."
    return {
        "q": a + "q_proj.weight", "k": a + "k_proj.weight",
        "v": a + "v_proj.weight", "o": a + "o_proj.weight",
        "gate": m + "gate_proj.weight", "up": m + "up_proj.weight",
        "down": m + "down_proj.weight",
        "in_norm": p + "input_layernorm.weight",
        "post_norm": p + "post_attention_layernorm.weight",
        "q_norm": a + "q_norm.weight", "k_norm": a + "k_norm.weight",
    }


def quantize_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8. `values` is [rows, cols]; returns (int8, scales)."""
    rows = values.shape[0]
    flat = values.reshape(rows, -1).astype(np.float32)
    scale = np.abs(flat).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(flat / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


Q4_GROUP = 64


def quantize_q4(values: np.ndarray, group: int = Q4_GROUP) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric 4-bit with one scale per `group` weights along each row (the
    usual "Q4" layout). Values -7..7 are stored as 1..15 (+8), two per byte:
    weight 2i in the low nibble, 2i+1 in the high one, so a little-endian u32
    holds weights 8j..8j+7 in nibble order. Returns (packed uint8 [rows, cols/2],
    scales float32 [rows, cols/group])."""
    rows = values.shape[0]
    flat = values.reshape(rows, -1).astype(np.float32)
    cols = flat.shape[1]
    if cols % group:
        raise ValueError(f"{cols} columns is not a multiple of the 4-bit group {group}")
    blocks = flat.reshape(rows, cols // group, group)
    scale = np.abs(blocks).max(axis=2) / 7.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(blocks / scale[:, :, None]), -7, 7).astype(np.int8).reshape(rows, cols)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale.astype(np.float32)


def dequantize_q4(packed: np.ndarray, scale: np.ndarray, group: int = Q4_GROUP) -> np.ndarray:
    rows = packed.shape[0]
    lo = (packed & 15).astype(np.int16) - 8
    hi = (packed >> 4).astype(np.int16) - 8
    q = np.empty((rows, packed.shape[1] * 2), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    return (q.reshape(rows, -1, group) * scale[:, :, None]).reshape(rows, -1)


def build_shard(model_dir: str | Path, start: int, end: int,
                include_edges: bool = False, bits: int = 8) -> tuple[dict, bytes]:
    cfg, _ = load_config(model_dir)
    reader = ShardReader(model_dir)
    blobs: list[bytes] = []
    tensors: list[dict] = []
    offset = 0

    def add(key: str, array: np.ndarray, quant: bool) -> None:
        nonlocal offset
        entry = {"key": key}
        if array.ndim == 1:
            data = array.astype(np.float32).tobytes()
            entry.update(rows=1, cols=int(array.size), quant="f32",
                         weight_offset=offset, scale_offset=None)
        elif quant and bits == 4:
            q, scales = quantize_q4(array)
            data = q.tobytes() + scales.tobytes()
            entry.update(rows=int(array.shape[0]), cols=int(array.shape[1]),
                         quant="int4", group=Q4_GROUP, weight_offset=offset,
                         scale_offset=offset + q.nbytes)
        elif quant:
            q, scales = quantize_rows(array)
            data = q.tobytes() + scales.tobytes()
            entry.update(rows=int(array.shape[0]), cols=int(array.shape[1]),
                         quant="int8", weight_offset=offset,
                         scale_offset=offset + q.tobytes().__len__())
        else:
            data = array.astype(np.float32).tobytes()
            entry.update(rows=int(array.shape[0]), cols=int(array.shape[1]),
                         quant="f32", weight_offset=offset, scale_offset=None)
        entry["nbytes"] = len(data)
        entry["scale_bytes"] = (len(data) - (entry["scale_offset"] - offset)
                                if entry["scale_offset"] is not None else 0)
        tensors.append(entry)
        blobs.append(data)
        offset += len(data)

    for layer in range(start, end):
        names = tensor_names(layer)
        for key in LAYER_TENSORS:
            value = reader.get(names[key]).numpy()
            add(f"{layer}.{key}", value, quant=key in PROJ_KEYS)
        tensors[-len(LAYER_TENSORS):][0]  # no-op, keeps ordering explicit

    if include_edges:
        embed = reader.get("model.embed_tokens.weight").numpy()
        add("embed", embed, quant=False)
        if not cfg.tie_word_embeddings:
            add("head", reader.get("lm_head.weight").numpy(), quant=False)
        add("final_norm", reader.get("model.norm.weight").numpy(), quant=False)

    blob = b"".join(blobs)
    manifest = {
        "model": str(Path(model_dir).name) + (".q4" if bits == 4 else ""),
        "start": start,
        "end": end,
        "layers": end - start,
        "hidden": cfg.hidden,
        "heads": cfg.heads,
        "kv_heads": cfg.kv_heads,
        "head_dim": cfg.head_dim,
        "intermediate": cfg.intermediate,
        "vocab": cfg.vocab,
        "eps": cfg.eps,
        "rope_theta": cfg.rope_theta,
        "tensors": tensors,
        "bits": bits,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    return manifest, blob


def shard_paths(cache_dir: Path, model: str, start: int, end: int) -> tuple[Path, Path]:
    # NB: Path.with_suffix() would strip ".0-28" as if it were a suffix, so the
    # range must be part of the explicit filename, never a suffix.
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = f"{model}.{start}-{end}"
    return cache_dir / f"{base}.json", cache_dir / f"{base}.bin"


def get_shard(model_dir: str | Path, start: int, end: int,
              cache_dir: str | Path = "shards", bits: int = 8) -> tuple[dict, bytes]:
    """Quantise once, reuse afterwards (a 28-layer 0.6B shard takes ~10 s)."""
    name = Path(model_dir).name + (".q4" if bits == 4 else "")
    meta, blob_path = shard_paths(Path(cache_dir), name, start, end)
    if meta.exists() and blob_path.exists():
        manifest = json.loads(meta.read_text())
        # Never serve a shard for the wrong range: a stale cache keyed by the
        # model name alone would hand a device the wrong layers.
        if manifest.get("start") == start and manifest.get("end") == end \
                and manifest.get("bits", 8) == bits:
            try:
                os.utime(blob_path)          # most recently used: evicted last
            except OSError:
                pass
            return manifest, blob_path.read_bytes()
    manifest, blob = build_shard(model_dir, start, end, bits=bits)
    _save_bounded(Path(cache_dir), meta, blob_path, manifest, blob)
    return manifest, blob


def _save_bounded(cache_dir: Path, meta: Path, blob_path: Path, manifest: dict,
                  blob: bytes) -> None:
    """Save a cut slice for next time, but never fill the disk: every re-plan
    can cut new ranges, and on 2026-11-16 ~40 of them (13 GB) filled it. Keeps
    the cache under QWENMESH_SHARD_CACHE_GB (default 3), evicting the least
    recently used slices, and saves nothing when under 2 GB would be left."""
    cap = float(os.environ.get("QWENMESH_SHARD_CACHE_GB", "3")) * 1e9
    if len(blob) > cap or shutil.disk_usage(cache_dir).free - len(blob) < 2e9:
        return
    bins = sorted(cache_dir.glob("*.bin"), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in bins)
    while bins and total + len(blob) > cap:
        old = bins.pop(0)
        total -= old.stat().st_size
        for path in (old, old.with_name(old.name[:-4] + ".json")):
            try:
                path.unlink()
            except OSError:
                pass
    try:
        meta.write_text(json.dumps(manifest))
        blob_path.write_bytes(blob)
    except OSError:                          # disk trouble: serve without saving
        for path in (meta, blob_path):
            try:
                path.unlink()
            except OSError:
                pass


_ = struct  # struct kept for callers that want to pack offsets ad hoc
