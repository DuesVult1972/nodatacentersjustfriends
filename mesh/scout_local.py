"""Scout on the device itself (2026-11-21).

Automatic (Butch): once a device's check shows it can hold Scout's whole small model
with room to spare and run it fast enough, Scout runs ON that device: its words
never leave it and no other device is needed. Otherwise the device uses Scout on
the network (the pool, or the host Mac until there is one).

What a device needs beyond the layer slices it already loads:
    /scout/local/info        which model, how big, how fast it must be
    /scout/tokenizer.json    the model's vocabulary + merges (for scout_tok.js)
    /scout/tokenizer.js      the tokenizer + chat template (mesh/static)
    /shard/head?model=M      the edges: token embeddings (int4, also the output
                             layer since Qwen3 small models tie them) + final norm
    /shard?model=M&start=..  layer slices of the small model (same format)
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

STATIC = Path(__file__).parent / "static"
# A device runs Scout itself when it is at least this fast (whole model, one
# token): ~8 words/s, about what Scout on the Mac feels like. Slower devices
# would make Scout feel worse than using the network.
LOCAL_MAX_MS_PER_TOKEN = 125.0
LOCAL_HEADROOM = 1.25          # room beyond the weights: KV cache, activations, the page
KV_CTX = 1024                  # tokens of conversation Scout keeps on the device
DEVICE_SESSIONS = 1            # conversations a device keeps room for (2 = also serves friends)


@lru_cache(maxsize=4)
def tokenizer_payload(model_dir) -> dict:
    tj = json.loads((Path(model_dir) / "tokenizer.json").read_text())
    v = tj["model"]["vocab"]
    vocab = [None] * (max(v.values()) + 1)
    for tok, i in v.items():
        vocab[i] = tok
    merges = [" ".join(m) if isinstance(m, list) else m for m in tj["model"]["merges"]]
    added = {a["content"]: a["id"] for a in tj["added_tokens"]}
    return {"vocab": vocab, "merges": merges, "added": added}


@lru_cache(maxsize=4)
def tokenizer_bytes(model_dir) -> bytes:
    return json.dumps(tokenizer_payload(str(model_dir)), separators=(",", ":")).encode()


def head_shard(model_dir, cache_dir="shards") -> tuple[dict, bytes]:
    """Token embeddings as int4 (group 64, the layers' format) + the final norm."""
    from .shard import Q4_GROUP, quantize_q4
    from .qwen3 import ShardReader, load_config

    name = Path(model_dir).name + ".q4"
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    meta_p, blob_p = cache / f"{name}.head.json", cache / f"{name}.head.bin"
    if meta_p.exists() and blob_p.exists():
        return json.loads(meta_p.read_text()), blob_p.read_bytes()
    cfg, _ = load_config(model_dir)
    if not cfg.tie_embeddings:
        raise ValueError(f"{name}: on-device Scout needs tied embeddings (small Qwen3 models)")
    reader = ShardReader(model_dir)
    embed = reader.get("model.embed_tokens.weight").float().numpy()
    norm = reader.get("model.norm.weight").float().numpy()
    packed, scales = quantize_q4(embed)
    blob = packed.tobytes() + scales.tobytes() + norm.astype("<f4").tobytes()
    manifest = {"model": name, "kind": "head", "vocab": int(embed.shape[0]), "hidden": int(embed.shape[1]),
                "eps": cfg.eps, "group": Q4_GROUP,
                "tensors": [
                    {"key": "embed", "rows": int(embed.shape[0]), "cols": int(embed.shape[1]), "quant": "int4",
                     "group": Q4_GROUP, "weight_offset": 0, "scale_offset": packed.nbytes,
                     "nbytes": packed.nbytes + scales.nbytes, "scale_bytes": scales.nbytes},
                    {"key": "final_norm", "rows": 1, "cols": int(norm.size), "quant": "f32",
                     "weight_offset": packed.nbytes + scales.nbytes, "scale_offset": None,
                     "nbytes": norm.size * 4, "scale_bytes": 0}],
                "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    blob_p.write_bytes(blob)
    meta_p.write_text(json.dumps(manifest))
    return manifest, blob


def info(state, kind: str = "") -> dict:
    """What a device needs to decide by itself whether it can run Scout."""
    lm = getattr(state, "light", None)
    path = getattr(lm, "path", None)
    if not path or getattr(state, "demo", False):
        return {"available": False, "why": "no small model on this host" if not path else "demo mode"}
    import os
    mode = os.environ.get("NODATACENTERSJUSTFRIENDS_DEVICE_SCOUT", "")
    if mode == "phones" and kind != "phone":
        # Decision #178 (11-23): capable phones run Scout 1.7B themselves; computers give
        # their memory to the crew and use the host's Scout
        return {"available": False, "why": "computers give their memory to the crew; Scout answers from the host"}
    if mode == "0":
        # a big crew model needs every bit of device memory (11-21, 30B on the PC):
        # Scout answers from the host and devices keep nothing back for it
        return {"available": False, "why": "Scout runs on the host while the crew needs all device memory"}
    from .qwen3 import load_config

    cfg, _ = load_config(path)
    q4_layer = _q4_layer_bytes(cfg)
    head = cfg.vocab * cfg.hidden // 2 + cfg.vocab * (cfg.hidden // 64) * 4 + cfg.hidden * 4
    # one conversation (its owner's) on the device: Butch 11-23, so a Pro Max fits the 1.7B
    # (two needed 1798 MB, the iPhone 16/17 Pro Max proved 1792). With one, the device does
    # not serve Scout's pool for friends; they keep using the host's Scout.
    kv = DEVICE_SESSIONS * (2 * cfg.layers * KV_CTX * cfg.kv_heads * cfg.head_dim * 4)
    need = int((cfg.layers * q4_layer + head + kv) * LOCAL_HEADROOM)
    return {"available": True, "model": Path(path).name + ".q4", "path_name": Path(path).name,
            "layers": cfg.layers, "hidden": cfg.hidden, "vocab": cfg.vocab, "heads": cfg.heads,
            "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim, "intermediate": cfg.intermediate,
            "weights_mb": round((cfg.layers * q4_layer + head) / 1e6),
            "need_mb": round(need / 1e6), "max_ms_per_token": LOCAL_MAX_MS_PER_TOKEN,
            "max_ctx": KV_CTX, "sessions": DEVICE_SESSIONS, "eos": [151645, 151643]}


def _q4_layer_bytes(cfg) -> int:
    proj = (cfg.heads * cfg.head_dim * cfg.hidden + 2 * cfg.kv_heads * cfg.head_dim * cfg.hidden
            + cfg.hidden * cfg.heads * cfg.head_dim + 3 * cfg.hidden * cfg.intermediate)
    return int(proj * (0.5 + 4 / 64)) + 4 * (2 * cfg.hidden + 2 * cfg.head_dim)


def capable(probe: dict, inf: dict) -> tuple[bool, str]:
    """The same rule the device applies (kept here so it is tested): memory the
    device held covers Scout with room to spare, and it is fast enough."""
    if not inf.get("available"):
        return False, inf.get("why", "no small model")
    mem = float((probe.get("mem") or {}).get("tested_mb") or 0)
    ms = float(probe.get("ms_per_layer_light") or 0) * inf["layers"]
    if mem < inf["need_mb"]:
        return False, f"needs {inf['need_mb']} MB, this device held {mem:.0f} MB"
    if not ms or ms > inf["max_ms_per_token"]:
        return False, f"about {ms:.0f} ms per word, Scout needs {inf['max_ms_per_token']:.0f} or less"
    return True, f"holds Scout ({inf['need_mb']} MB) at about {ms:.0f} ms per word"
