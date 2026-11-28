"""Scout's files for the site (11-28, Butch: "lets get scout online again"): the official
Qwen/Qwen3-1.7B cut to 4-bit once (one slice per layer, plus its first/last step: the
token embeddings, which small Qwen3 models also use as the output layer, and the final norm).
Written in pieces under Cloudflare's 25 MiB file limit; the Worker stitches them back together.
The site's copy is the fallback: devices that have Scout share it with each other first.

    .venv/bin/python scripts/make_scout.py [models/Qwen3-1.7B] [scout_files]
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PART = 24 * 1024 * 1024


def write_parts(out: Path, name: str, blob: bytes) -> int:
    n = 0
    for i in range(0, len(blob), PART):
        (out / f"{name}.{n:02d}.bin").write_bytes(blob[i:i + PART])
        n += 1
    return n


def main() -> None:
    model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "models" / "Qwen3-1.7B")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "scout_files")
    from mesh import scout_local
    from mesh.qwen3 import load_config
    from mesh.shard import get_shard

    shutil.rmtree(out, ignore_errors=True)
    (out / "parts").mkdir(parents=True)
    cfg, _ = load_config(str(model_dir))
    cut = out / ".cut"
    # one slice per layer, like the crew's (devices load and share layer by layer)
    (out / "layers").mkdir()
    total = parts = 0
    for layer in range(cfg.layers):
        manifest, blob = get_shard(str(model_dir), layer, layer + 1, cache_dir=str(cut), bits=4)
        manifest["parts"] = write_parts(out / "parts", f"layer{layer}", blob)
        (out / "layers" / f"{layer}.json").write_text(json.dumps(manifest))
        total += len(blob); parts += manifest["parts"]
    hm, hb = scout_local.head_shard(str(model_dir), cache_dir=str(cut))
    hm["parts"] = write_parts(out / "parts", "head", hb)
    (out / "head.json").write_text(json.dumps(hm))

    class State:   # what scout_local.info reads
        demo = False
        light = type("L", (), {"path": str(model_dir)})()
    info = scout_local.info(State(), "computer")
    info["weights_mb"] = round((total + len(hb)) / 1e6)
    (out / "info.json").write_text(json.dumps(info))
    shutil.rmtree(cut, ignore_errors=True)
    print(json.dumps({"layers_mb": round(total / 1e6), "head_mb": round(len(hb) / 1e6),
                      "parts": parts + hm["parts"], "need_mb": info["need_mb"]}))


if __name__ == "__main__":
    main()
