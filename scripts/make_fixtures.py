"""Cut the test model's files once (11-27, the old host retired): what scripts/testserver.mjs
serves to the page-host tests. One layer at a time, with its manifest; the edges; the model
description; the tokenizer.

    .venv/bin/python scripts/make_fixtures.py [models/Qwen3-0.6B] [fixtures/qwen3-0.6b]
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "models" / "Qwen3-0.6B")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "fixtures" / "qwen3-0.6b")
    from mesh.hostedges import edges
    from mesh.qwen3 import load_config
    from mesh.shard import get_shard

    cfg, _ = load_config(str(model_dir))
    (out / "shard").mkdir(parents=True, exist_ok=True)
    layer_bytes = 0
    for layer in range(cfg.layers):
        manifest, blob = get_shard(str(model_dir), layer, layer + 1, cache_dir=str(out / ".cut"), bits=8)
        (out / "shard" / f"{layer}.json").write_text(json.dumps(manifest))
        (out / "shard" / f"{layer}.bin").write_bytes(blob)
        layer_bytes = max(layer_bytes, len(blob))
        print(f"layer {layer}: {len(blob)} bytes", flush=True)
    meta, blob_path = edges(str(model_dir), cache_dir=str(out / ".cut"))
    shutil.copy(blob_path, out / "edges.bin")
    (out / "edges_meta").write_text(json.dumps(meta))
    shutil.copy(model_dir / "tokenizer.json", out / "tokenizer.json")
    (out / "model").write_text(json.dumps({
        "model_id": model_dir.name, "shard_model": model_dir.name, "bits": 8, "layers": cfg.layers,
        "hidden": cfg.hidden, "heads": cfg.heads, "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim,
        "intermediate": cfg.intermediate, "layer_bytes": layer_bytes}))
    shutil.rmtree(out / ".cut", ignore_errors=True)
    print(f"fixtures in {out}")


if __name__ == "__main__":
    main()
