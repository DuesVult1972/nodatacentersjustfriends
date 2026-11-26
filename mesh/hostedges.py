"""What a device needs to take the host role (Decision #184): the model's edges (token
embeddings, final norm, output layer) at full precision, the tokenizer, and the stop
tokens. Served like any slice so the page host (mesh/static/pagehost.mjs) gives the same
words as the Python host: bfloat16 widened to float32 is exact.

    meta   {vocab, hidden, eps, layers, tied, embed:[off,n], head:[off,n], norm:[off,n], eos:[ids]}
    blob   embed (bf16) | head (bf16, only when not tied) | final norm (float32)
"""
from __future__ import annotations

import json
from pathlib import Path


def edges(model_dir, cache_dir="shards") -> tuple[dict, Path]:
    import torch

    from .qwen3 import load_config, load_edges

    name = Path(model_dir).name
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    meta_p, blob_p = cache / f"{name}.edges.json", cache / f"{name}.edges.bin"
    if meta_p.exists() and blob_p.exists():
        return json.loads(meta_p.read_text()), blob_p
    cfg, _ = load_config(model_dir)
    embed, norm, head = load_edges(model_dir, cfg, dtype=torch.bfloat16)
    tied = head is embed
    parts, meta, off = [], {}, 0
    for key, t in (("embed", embed), ("head", None if tied else head)):
        if t is None:
            continue
        raw = t.contiguous().view(torch.int16).numpy().tobytes()
        meta[key] = [off, len(raw)]
        parts.append(raw)
        off += len(raw)
    nraw = norm.float().numpy().tobytes()
    meta["norm"] = [off, len(nraw)]
    parts.append(nraw)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    meta.update(vocab=int(embed.shape[0]), hidden=int(embed.shape[1]), eps=float(cfg.eps),
                layers=int(cfg.layers), tied=tied, eos=sorted(int(i) for i in tok.all_special_ids),
                model=name)
    tmp = blob_p.with_suffix(".part")
    with open(tmp, "wb") as f:
        for p in parts:
            f.write(p)
    tmp.replace(blob_p)
    meta_p.write_text(json.dumps(meta))
    return meta, blob_p
