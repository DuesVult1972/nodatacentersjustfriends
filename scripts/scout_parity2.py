"""Reference built from the EXACT bytes a device downloads (cached shards), to
separate weight problems from engine problems."""
import base64
import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from mesh.scout_local import head_shard  # noqa: E402
from mesh.shard import dequantize_q4, get_shard  # noqa: E402

path = "models/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()


def tensors(manifest, blob):
    out = {}
    for t in manifest["tensors"]:
        raw = blob[t["weight_offset"]: t["weight_offset"] + t["nbytes"]]
        if t["quant"] == "int4":
            nb = t["rows"] * t["cols"] // 2
            p = np.frombuffer(raw[:nb], dtype=np.uint8).reshape(t["rows"], t["cols"] // 2)
            sc = np.frombuffer(raw[nb:], dtype="<f4").reshape(t["rows"], t["cols"] // 64)
            out[t["key"]] = dequantize_q4(p, sc)
        else:
            out[t["key"]] = np.frombuffer(raw, dtype="<f4").reshape(-1)
    return out


names = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
         "in_norm": "input_layernorm", "post_norm": "post_attention_layernorm",
         "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm"}
diffs = {}
with torch.no_grad():
    for l, layer in enumerate(model.model.layers):
        m, b = get_shard(path, l, l + 1, bits=4)
        ts = tensors(m, b)
        for key, attr in names.items():
            mod = layer
            for a in attr.split("."):
                mod = getattr(mod, a)
            w = torch.from_numpy(ts[f"{l}.{key}"].copy()).float().reshape(mod.weight.shape)
            diffs[key] = max(diffs.get(key, 0), float((w - mod.weight).abs().max()))
            mod.weight.copy_(w)
    hm, hb = head_shard(path)
    hs = tensors(hm, hb)
    model.model.embed_tokens.weight.copy_(torch.from_numpy(hs["embed"].copy()))
    model.model.norm.weight.copy_(torch.from_numpy(hs["final_norm"].copy()))
    print("max change vs original weights per tensor kind:", {k: round(v, 4) for k, v in diffs.items()})
    dev = json.load(open(sys.argv[1]))
    ids = torch.tensor([dev["ids"]])
    f32 = lambda s: np.frombuffer(base64.b64decode(s), dtype="<f4")
    ref = model(ids).logits[0, -1].numpy(); d = f32(dev["logits"])
    ref0 = model(ids[:, :1]).logits[0, -1].numpy(); d0 = f32(dev["logits0"])
    print("full prompt: max|diff|", float(np.abs(ref - d).max()), "argmax", int(ref.argmax()), int(d.argmax()))
    print("position 0:  max|diff|", float(np.abs(ref0 - d0).max()), "argmax", int(ref0.argmax()), int(d0.argmax()))
    # where does it go wrong? embedding of the first token, then each layer's output at position 0
    e = model.model.embed_tokens(ids[:, :1])
    print("embedding |x| of token", int(ids[0, 0]), float(e.abs().max()))
