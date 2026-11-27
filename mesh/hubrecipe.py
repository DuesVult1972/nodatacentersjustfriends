"""Layers straight from Hugging Face (Butch 11-26: "yes build it, check first").

A device builds a layer slice from the model's public files on Hugging Face instead of
downloading it from the host: the host's upload (~2 Mbit/s to outside devices on 11-26)
stops being the limit (a browser on the deployed page got 93 Mbit/s from Hugging Face).

Checked first (11-26): the compressed-tensors int4 checkpoint packs 8 codes per int32,
lowest nibble first, stored as code+8 - byte for byte our int4 layout. So a layer is
  - weights: copied as they are
  - scales: bfloat16 -> float32, each repeated group/64 times (our group is 64)
  - router, norms: bfloat16 -> float32
and the result is identical to what mesh/shard.py builds: the same SHA-256 as the host's
manifest, so the device's checksum check is unchanged and any mismatch falls back to the
host.

A recipe (one per layer) tells the device what to fetch and how to lay it out:
  {"model", "layer", "repo", "rev", "files": [names],
   "ranges": [[file_index, start, end), ...],       # byte ranges to download, in order
   "ops": [[op, offset, count, repeat], ...]}       # offset into the downloaded bytes
  op 0 = copy `count` bytes; op 1 = `count` bf16 values -> f32;
  op 2 = `count` bf16 values -> f32, each written `repeat` times;
Only checkpoints whose layers can be copied exactly get recipes (none = the host serves).
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from .qwen3 import load_config
from .shard import MOE_LAYER_TENSORS, Q4_GROUP, tensor_names

HUB_REPOS = {   # local model folder -> (Hugging Face repo, pinned revision)
    "Qwen3-30B-A3B-2507-AWQ": ("stelterlab/Qwen3-30B-A3B-Instruct-2507-AWQ",
                               "d1a5d0d183a72483152c37ebdb88d4a015a3c8ea"),
}


class Unsupported(Exception):
    pass


def _headers(model_dir: Path) -> dict:
    """tensor name -> (file, absolute start, end, dtype, shape)"""
    out = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            out[k] = (f.name, 8 + n + a, 8 + n + b, v["dtype"], v["shape"])
    return out


def layer_recipe(model_dir: str | Path, layer: int, heads: dict | None = None) -> dict:
    model_dir = Path(model_dir)
    if model_dir.name not in HUB_REPOS:
        raise Unsupported("no public copy known for this model")
    cfg, _ = load_config(model_dir)
    if not cfg.experts:
        raise Unsupported("only mixture-of-experts int4 checkpoints are copied exactly")
    heads = heads or _headers(model_dir)
    pieces = []          # (name, kind, repeat) in our output order

    def q4(name: str):
        base = name[: -len(".weight")]
        pk, sc = heads.get(base + ".weight_packed"), heads.get(base + ".weight_scale")
        if not pk or not sc or pk[3] != "I32" or sc[3] != "BF16":
            raise Unsupported(f"{name} is not int4 compressed-tensors")
        rows, packed_cols = pk[4]
        cols = packed_cols * 8
        shp = heads.get(base + ".weight_shape")
        if shp is not None:
            # weight_shape is a tiny tensor: read it to be sure no trimming is needed
            with open(model_dir / shp[0], "rb") as fh:
                fh.seek(shp[1])
                raw = fh.read(shp[2] - shp[1])
            dims = np.frombuffer(raw, dtype={"I64": np.int64, "I32": np.int32}[shp[3]]).tolist()
            if dims != [rows, cols]:
                raise Unsupported(f"{name}: stored shape {dims} needs trimming")
        group = cols // sc[4][1]
        if group % Q4_GROUP:
            raise Unsupported(f"{name}: group {group}")
        return base + ".weight_packed", base + ".weight_scale", group // Q4_GROUP, sc[4]

    def f32(name: str):
        t = heads[name]
        if t[3] not in ("BF16", "F32"):
            raise Unsupported(f"{name} is {t[3]}")
        pieces.append((name, "bf16" if t[3] == "BF16" else "copy", 1, None))

    names = tensor_names(layer)
    m = f"model.layers.{layer}.mlp."
    for key in MOE_LAYER_TENSORS:
        if key in ("q", "k", "v", "o"):
            w, s, r, shape = q4(names[key])
            pieces.append((w, "copy", 1, None))
            pieces.append((s, "scale", r, shape))
        elif key == "router":
            f32(m + "gate.weight")
        elif key in ("egu", "edown"):
            parts = ("gate", "up") if key == "egu" else ("down",)
            ws, ss = [], []
            for e in range(cfg.experts):
                for nm in parts:
                    w, s, r, shape = q4(f"{m}experts.{e}.{nm}_proj.weight")
                    ws.append((w, "copy", 1, None))
                    ss.append((s, "scale", r, shape))
            pieces.extend(ws)        # all packed weights, then all scales (as build_shard concatenates)
            pieces.extend(ss)
        else:
            f32(names[key])

    # download ranges: every source tensor's bytes, merged where they touch
    spans = sorted({(heads[n][0], heads[n][1], heads[n][2]) for n, *_ in pieces})
    files = sorted({s[0] for s in spans})
    ranges = []
    for f, a, b in spans:
        fi = files.index(f)
        if ranges and ranges[-1][0] == fi and ranges[-1][2] == a:
            ranges[-1][2] = b
        else:
            ranges.append([fi, a, b])
    # where each source tensor lands in the concatenated download
    base_of, pos = [], 0
    for fi, a, b in ranges:
        base_of.append((fi, a, b, pos))
        pos += b - a

    def local(name: str) -> int:
        f, a, _, _, _ = heads[name]
        fi = files.index(f)
        for rfi, ra, rb, p in base_of:
            if rfi == fi and ra <= a < rb:
                return p + (a - ra)
        raise AssertionError(name)

    ops = []
    for name, kind, rep, shape in pieces:
        f, a, b, _, _ = heads[name]
        off, nbytes = local(name), b - a
        if kind == "copy":
            op = [0, off, nbytes, 1]
        elif kind == "bf16":
            op = [1, off, nbytes // 2, 1]
        else:   # scales: rows x groups, each value repeated rep times along the row
            op = [2, off, nbytes // 2, rep]
        if ops and ops[-1][0] == op[0] == 0 and ops[-1][1] + ops[-1][2] == op[1]:
            ops[-1][2] += op[2]      # adjacent copies become one
        else:
            ops.append(op)
    repo, rev = HUB_REPOS[model_dir.name]
    return {"model": model_dir.name + ".q4", "layer": layer, "repo": repo, "rev": rev,
            "files": files, "ranges": ranges, "ops": ops, "download_bytes": pos}


def build_from_recipe(model_dir: str | Path, recipe: dict) -> bytes:
    """What the device does, in Python (the check that a recipe is right)."""
    model_dir = Path(model_dir)
    got = bytearray()
    for fi, a, b in recipe["ranges"]:
        with open(model_dir / recipe["files"][fi], "rb") as fh:
            fh.seek(a)
            got += fh.read(b - a)
    src = memoryview(bytes(got))
    out = []
    for op, off, n, rep in recipe["ops"]:
        if op == 0:
            out.append(bytes(src[off:off + n]))
        else:
            v = np.frombuffer(src[off:off + 2 * n], dtype=np.uint16).astype(np.uint32) << 16
            f = v.view(np.float32)
            out.append((np.repeat(f, rep) if op == 2 else f).tobytes())
    return b"".join(out)


def edges_recipe(model_dir: str | Path, meta: dict, heads: dict | None = None) -> dict:
    """The host role's edges (mesh/hostedges.py layout) from Hugging Face: input table and
    output layer copied (bf16), final norm widened to f32. `parts` are in output order,
    one download each, so a page writes them straight into the blob (no second copy)."""
    model_dir = Path(model_dir)
    if model_dir.name not in HUB_REPOS:
        raise Unsupported("no public copy known for this model")
    heads = heads or _headers(model_dir)
    names = [("model.embed_tokens.weight", 0)]
    if not meta.get("tied"):
        names.append(("lm_head.weight", 0))
    names.append(("model.norm.weight", 1))
    files = sorted({heads[n][0] for n, _ in names})
    parts = []
    for n, op in names:
        f, a, b, dtype, _ = heads[n]
        if dtype != "BF16":
            raise Unsupported(f"{n} is {dtype}")
        parts.append([files.index(f), a, b, op])
    repo, rev = HUB_REPOS[model_dir.name]
    return {"model": model_dir.name, "repo": repo, "rev": rev, "files": files, "parts": parts, "meta": meta}


def build_edges_from_recipe(model_dir: str | Path, recipe: dict) -> bytes:
    model_dir = Path(model_dir)
    out = []
    for fi, a, b, op in recipe["parts"]:
        with open(model_dir / recipe["files"][fi], "rb") as fh:
            fh.seek(a)
            raw = fh.read(b - a)
        if op == 0:
            out.append(raw)
        else:
            v = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            out.append(v.view(np.float32).tobytes())
    return b"".join(out)


def write_recipes(model_dir: str | Path, out_dir: str | Path) -> int:
    model_dir = Path(model_dir)
    cfg, _ = load_config(model_dir)
    heads = _headers(model_dir)
    target = Path(out_dir) / (model_dir.name + ".q4")
    target.mkdir(parents=True, exist_ok=True)
    for layer in range(cfg.layers):
        (target / f"{layer}.json").write_text(json.dumps(layer_recipe(model_dir, layer, heads), separators=(",", ":")))
    meta_p = Path("shards") / f"{model_dir.name}.edges.json"     # the host's edges description
    if not meta_p.exists():
        meta_p = Path(__file__).resolve().parent.parent / "shards" / f"{model_dir.name}.edges.json"
    if meta_p.exists():
        er = edges_recipe(model_dir, json.loads(meta_p.read_text()), heads)
        er["sha256"] = sha256(build_edges_from_recipe(model_dir, er))   # the page checks every byte
        (target / "edges.json").write_text(json.dumps(er, separators=(",", ":")))
    return cfg.layers


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
