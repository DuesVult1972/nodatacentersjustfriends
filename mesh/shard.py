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
import threading
import struct
from pathlib import Path

import numpy as np

from .qwen3 import PROJ_KEYS, Qwen3Config, ShardReader, load_config

# key order matters: the browser allocates buffers in this order
LAYER_TENSORS = ("q", "k", "v", "o", "gate", "up", "down",
                 "in_norm", "post_norm", "q_norm", "k_norm")


# mixture-of-experts layers: the 128 experts of a layer travel as two big int4
# matrices -- "egu" = every expert's gate rows then up rows ([E*2*I, H]) and
# "edown" = every expert's down rows ([E*H, I]) -- plus the router as f32 [E, H].
MOE_LAYER_TENSORS = ("q", "k", "v", "o", "router", "egu", "edown",
                     "in_norm", "post_norm", "q_norm", "k_norm")


def pack_q4_codes(codes: np.ndarray, scale: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    """Checkpoint int4 codes (-8..7) + scales per `group` -> our Q4 layout (group 64)
    with no re-rounding: a scale per 128 becomes the same scale for both halves."""
    if group % Q4_GROUP:
        raise ValueError(f"group {group} is not a multiple of {Q4_GROUP}")
    u = (codes.astype(np.int16) + 8).astype(np.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return packed, np.repeat(scale.astype(np.float32), group // Q4_GROUP, axis=1)


def q4_of(reader, name: str):
    """(packed, scales) for one projection: exact copy when the checkpoint is int4
    already, else quantised here."""
    direct = reader.q4_codes(name) if hasattr(reader, "q4_codes") else None
    if direct is not None:
        codes, scale, group = direct
        return pack_q4_codes(codes.numpy(), scale.numpy(), group)
    return quantize_q4(reader.get(name).numpy())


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

    def add_q4(key: str, packed: np.ndarray, scales: np.ndarray, rows: int, cols: int) -> None:
        nonlocal offset
        data = packed.tobytes() + scales.tobytes()
        tensors.append({"key": key, "rows": rows, "cols": cols, "quant": "int4",
                        "group": Q4_GROUP, "weight_offset": offset,
                        "scale_offset": offset + packed.nbytes, "nbytes": len(data),
                        "scale_bytes": scales.nbytes})
        blobs.append(data)
        offset += len(data)

    for layer in range(start, end):
        names = tensor_names(layer)
        if cfg.experts and bits == 4:
            m = f"model.layers.{layer}.mlp."
            for key in MOE_LAYER_TENSORS:
                if key in ("q", "k", "v", "o"):
                    pk, sc = q4_of(reader, names[key])
                    add_q4(f"{layer}.{key}", pk, sc, pk.shape[0], pk.shape[1] * 2)
                elif key == "router":
                    add(f"{layer}.router", reader.get(m + "gate.weight").numpy(), quant=False)
                elif key in ("egu", "edown"):
                    parts = ("gate", "up") if key == "egu" else ("down",)
                    pks, scs = [], []
                    for e in range(cfg.experts):
                        for nm in parts:
                            pk, sc = q4_of(reader, f"{m}experts.{e}.{nm}_proj.weight")
                            pks.append(pk)
                            scs.append(sc)
                    pk, sc = np.concatenate(pks), np.concatenate(scs)
                    add_q4(f"{layer}.{key}", pk, sc, pk.shape[0], pk.shape[1] * 2)
                    del pks, scs, pk, sc
                else:
                    add(f"{layer}.{key}", reader.get(names[key]).numpy(), quant=False)
            continue
        for key in LAYER_TENSORS:
            value = reader.get(names[key]).numpy()
            add(f"{layer}.{key}", value, quant=key in PROJ_KEYS)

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
        "moe": ({"experts": cfg.experts, "top_k": cfg.experts_per_tok,
                 "inter": cfg.moe_intermediate, "norm_topk": cfg.norm_topk}
                if cfg.experts else None),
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


_BUILD_LOCK = threading.Lock()


def get_manifest(model_dir: str | Path, start: int, end: int,
                 cache_dir: str | Path = "shards", bits: int = 8) -> dict:
    """Just the description of a slice. Devices ask for it before every layer, and
    one that already saved the layer needs nothing else: answer from the kept
    .json instead of cutting the layer again (11-21: a 30B reload would re-cut
    41 layers, ~8 minutes, only to describe them)."""
    name = Path(model_dir).name + (".q4" if bits == 4 else "")
    meta, _ = shard_paths(Path(cache_dir), name, start, end)
    if meta.exists():
        try:
            m = json.loads(meta.read_text())
            if m.get("start") == start and m.get("end") == end and m.get("bits", 8) == bits and m.get("sha256"):
                return m
        except (OSError, ValueError):
            pass
    return get_shard(model_dir, start, end, cache_dir=cache_dir, bits=bits)[0]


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
    # one cut at a time: cutting a big layer (30B: 128 experts) needs a few GB
    # of working memory, and many devices asking at once used to cut many in
    # parallel (11-21: the Mac fell to 20% free and the watchdog stopped the host)
    with _BUILD_LOCK:
        # and only with room for it: wait, or tell the device the host is short,
        # instead of pushing the Mac past the watchdog line
        from . import memguard
        try:
            from .qwen3 import load_config
            need = int(5 * _layer_params(load_config(model_dir)[0]) * 0.5625 * (end - start))
            memguard.wait_for(need, f"cutting layers {start}-{end}",
                              log=lambda e: print(json.dumps(e), flush=True))
        except memguard.NoRoom:
            raise
        except Exception:  # noqa: BLE001 - an estimate must never block serving
            pass
        if meta.exists() and blob_path.exists():           # another request just cut it
            manifest = json.loads(meta.read_text())
            if manifest.get("start") == start and manifest.get("end") == end and manifest.get("bits", 8) == bits:
                return manifest, blob_path.read_bytes()
        manifest, blob = build_shard(model_dir, start, end, bits=bits)
        _save_bounded(Path(cache_dir), meta, blob_path, manifest, blob)
    return manifest, blob


def _save_bounded(cache_dir: Path, meta: Path, blob_path: Path, manifest: dict,
                  blob: bytes) -> None:
    """Save a cut slice for next time, but never fill the disk: every re-plan
    can cut new ranges, and on 2026-11-16 ~40 of them (13 GB) filled it. Keeps
    the cache under NODATACENTERSJUSTFRIENDS_SHARD_CACHE_GB (default 3), evicting the least
    recently used slices, and saves nothing when under 2 GB would be left."""
    cap = float(os.environ.get("NODATACENTERSJUSTFRIENDS_SHARD_CACHE_GB", "3")) * 1e9
    if len(blob) > cap or shutil.disk_usage(cache_dir).free - len(blob) < 2e9:
        return
    # several layer requests run at once and evict side by side: a file another
    # request already removed is simply gone (it used to crash the request)
    bins = []
    for p in cache_dir.glob("*.bin"):
        try:
            st = p.stat()
        except OSError:
            continue
        bins.append((st.st_mtime, st.st_size, p))
    bins.sort()
    total = sum(size for _, size, _ in bins)
    while bins and total + len(blob) > cap:
        _, size, old = bins.pop(0)
        total -= size
        try:
            old.unlink()        # the tiny .json stays: a device with a saved copy only needs that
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


def _layer_params(cfg) -> int:
    """Weights in one layer (moved from the retired mesh/host.py, 11-29): every expert is held."""
    attn = (cfg.hidden * (cfg.heads * cfg.head_dim) * 2
            + cfg.hidden * (cfg.kv_heads * cfg.head_dim) * 2)
    if getattr(cfg, "experts", 0):
        return attn + cfg.experts * 3 * cfg.hidden * cfg.moe_intermediate + cfg.hidden * cfg.experts
    return attn + cfg.hidden * cfg.intermediate * 3
