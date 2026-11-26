"""Device math check (docs/DEVICE_RULES.md gap 3, 2026-11-25).

A device's slice is checked by SHA-256 when it downloads, but nothing checked that
the numbers it sends back are right: a bad GPU driver, a broken kernel or a dishonest
device could change answers silently (principle 4: answers never come back wrong).

The check: one fixed input vector (gpucheck.case_vector) through the device's whole
slice, compared with the host's own reference for the exact same quantized weights.
The reference is computed one layer at a time (only one layer's weights in memory;
for a mixture-of-experts layer only the experts the router picks are dequantized),
and cached on disk per model + slice, so a slice is computed once.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import torch

# A device runs the same quantized weights, but its own kernels (float16 on some
# GPUs): small differences add up over many layers. A wrong device is far off
# (a broken kernel or noise gives cosine well under 0.9).
COS_MIN = float(os.environ.get("NODATACENTERSJUSTFRIENDS_CHECK_COS", "0.99"))
REL_MAX = float(os.environ.get("NODATACENTERSJUSTFRIENDS_CHECK_REL", "0.15"))
SESSION = "mathcheck"
CACHE = Path.home() / ".nodatacentersjustfriends" / "mathcheck"
_ref_lock = threading.Lock()          # one reference computed at a time (host memory)


class _LazyExperts:
    """Experts of one MoE layer, dequantized only when the router picks them."""

    def __init__(self, reader, prefix: str, count: int):
        self.reader, self.prefix, self.count, self.cache = reader, prefix, count, {}

    def _proj(self, name):
        from .shard import dequantize_q4, q4_of

        packed, scale = q4_of(self.reader, name)
        return torch.from_numpy(np.ascontiguousarray(dequantize_q4(packed, scale).T))

    def __getitem__(self, e: int):
        if e not in self.cache:
            self.cache[e] = tuple(self._proj(f"{self.prefix}mlp.experts.{e}.{nm}_proj.weight")
                                  for nm in ("gate", "up", "down"))
        return self.cache[e]

    def __len__(self):
        return self.count

    def to(self, device=None, dtype=None):
        return self


def _layer(model_dir: str, cfg, layer: int, bits: int) -> dict:
    from .gpucheck import dequantized_blocks

    if not cfg.experts:
        return dequantized_blocks(model_dir, layer, layer + 1, bits=bits)[0]
    from .qwen3 import ShardReader
    from .shard import dequantize_q4, q4_of

    reader = ShardReader(model_dir)
    p = f"model.layers.{layer}."

    def proj(name):
        packed, scale = q4_of(reader, name)
        return torch.from_numpy(np.ascontiguousarray(dequantize_q4(packed, scale).T))
    block = {k: proj(p + f"self_attn.{k}_proj.weight") for k in ("q", "k", "v", "o")}
    for key, name in (("in_norm", "input_layernorm"), ("post_norm", "post_attention_layernorm"),
                      ("q_norm", "self_attn.q_norm"), ("k_norm", "self_attn.k_norm")):
        block[key] = reader.get(p + name + ".weight").to(dtype=torch.float32)
    block["router"] = reader.get(p + "mlp.gate.weight").t().contiguous().to(dtype=torch.float32)
    block["experts"] = _LazyExperts(reader, p, cfg.experts)
    return block


def case_input(hidden: int, rows: int = 1) -> torch.Tensor:
    from .gpucheck import case_vector

    return torch.from_numpy(np.tile(case_vector(hidden), (rows, 1)).copy())


def compute(model_dir: str, cfg, start: int, end: int, bits: int, x: torch.Tensor) -> np.ndarray:
    """The slice's output for input rows x (positions 0..n-1, a fresh session), from
    the host's own copy of the quantized weights, one layer in memory at a time."""
    from .qwen3 import BlockRunner

    with _ref_lock:
        h = x.to(torch.float32)
        with torch.no_grad():
            for layer in range(start, end):
                runner = BlockRunner(cfg, [_layer(model_dir, cfg, layer, bits)], layer, device="cpu")
                h = runner.forward("ref", 0, h)
                del runner
        return h.numpy().reshape(-1).astype(np.float32)


def reference(model_dir: str, cfg, model_id: str, start: int, end: int, bits: int) -> np.ndarray:
    """The slice's output for the fixed case input. Cached per model + slice."""
    path = CACHE / f"{model_id}-b{bits}-{start}-{end}.npy"
    try:
        return np.load(path)
    except (OSError, ValueError):
        pass
    out = compute(model_dir, cfg, start, end, bits, case_input(cfg.hidden))
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    except OSError:
        pass
    return out


def boundaries(model_dir: str, cfg, model_id: str, bits: int) -> np.ndarray:
    """11-26: the fixed case carried through EVERY layer once: row L is the activation
    entering layer L (row 0 = the case input, row cfg.layers = after the last layer).
    Any slice [s, e) is then a lookup: input row s, expected row e. The per-slice cache
    rebuilt a whole slice on the host for every new plan (the 11-25 memory trip)."""
    path = CACHE / f"{model_id}-b{bits}-boundaries.npy"
    try:
        out = np.load(path)
        if out.shape[0] == cfg.layers + 1:
            return out
    except (OSError, ValueError):
        pass
    from .qwen3 import BlockRunner
    rows = []
    with _ref_lock, torch.no_grad():
        h = case_input(cfg.hidden).to(torch.float32)
        rows.append(h.numpy().reshape(-1).copy())
        for layer in range(cfg.layers):
            runner = BlockRunner(cfg, [_layer(model_dir, cfg, layer, bits)], layer, device="cpu")
            h = runner.forward("ref", 0, h)
            del runner
            rows.append(h.numpy().reshape(-1).astype(np.float32).copy())
    out = np.stack(rows)
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    except OSError:
        pass
    return out


def fixed_case(model_dir: str, cfg, model_id: str, start: int, end: int, bits: int):
    """(input rows, expected output) for slice [start, end) from the boundaries."""
    b = boundaries(model_dir, cfg, model_id, bits)
    return torch.from_numpy(b[start].reshape(1, -1).copy()), b[end]


def check_input(recent: list, hidden: int, rows: int = 4) -> torch.Tensor:
    """11-25: the input for one check. The fixed case vector is in the public code, so
    a dishonest device could spot it and answer it right while changing real answers.
    A check instead uses rows that really flowed into this device recently (it has
    seen them already; the order is shuffled), topped up with fresh random rows. It
    looks like the start of any conversation."""
    import random

    pool = list(recent)
    random.shuffle(pool)
    picked = [r.reshape(1, -1).to(torch.float32) for r in pool[:rows]]
    rng = np.random.default_rng()
    while len(picked) < rows:
        picked.append(torch.from_numpy((rng.standard_normal((1, hidden)) * 0.5).astype(np.float32)))
    return torch.cat(picked, 0)


def verdict(got: np.ndarray, want: np.ndarray) -> dict:
    got = np.asarray(got, dtype=np.float32).reshape(-1)
    want = np.asarray(want, dtype=np.float32).reshape(-1)[-got.size:]
    denom = float(np.linalg.norm(want)) or 1.0
    norm = float(np.linalg.norm(got)) or 1.0
    cos = float(np.dot(got, want) / (norm * denom))
    rel = float(np.linalg.norm(got - want) / denom)
    ok = bool(np.isfinite(cos) and np.isfinite(rel) and cos >= COS_MIN and rel <= REL_MAX)
    return {"ok": ok, "cosine": round(cos, 5) if np.isfinite(cos) else None,
            "relative_l2": round(rel, 5) if np.isfinite(rel) else None}


def run_on(peer, x: torch.Tensor) -> np.ndarray:
    """Input rows through one device's slice, in a session named like any real one
    (then freed)."""
    import uuid

    session = uuid.uuid4().hex
    try:
        out = peer.forward(session, 0, x)
    finally:
        try:
            peer.reset(session)
        except Exception:  # noqa: BLE001 - the verdict matters, not the cleanup
            pass
    return out.detach().cpu().numpy().reshape(-1) if hasattr(out, "detach") else np.asarray(out).reshape(-1)


def run_on_helper(helper, model_id: str, start: int, end: int, x: torch.Tensor,
                  timeout: float = 900, extra: dict | None = None) -> np.ndarray:
    """A helper device (Decision #180: too small to carry layers) computes the same
    slice one layer at a time from its own copy, off the answer's path. The host
    then only computes when the two disagree."""
    rows, hidden = x.shape
    reply, blob = helper._call({"op": "check", "model": model_id, "start": int(start), "end": int(end),
                                "n": int(rows), "hidden": int(hidden), "wire": "f32", **(extra or {})},
                               x.detach().cpu().numpy().astype("<f4").tobytes(),
                               timeout=timeout, idle=60)
    have = getattr(helper, "have", None)
    if have is not None:              # the pieces it now keeps also seed others
        have.update(reply.get("have") or [])
    return np.frombuffer(blob, dtype="<f4").astype(np.float32).copy()
