"""Reference for Scout on a device: the SAME 4-bit weights the device gets (shard
format: Q4 group 64 for the 7 projections + the tied embedding/output layer, f32
norms), run in float32 by Hugging Face on the CPU, greedy. The device's words
should match these exactly (tiny float differences can only flip a near-tie).

    .venv/bin/python scripts/scout_parity.py "Name three colors of the rainbow." 13
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from mesh.shard import dequantize_q4, quantize_q4  # noqa: E402

question, n = sys.argv[1], int(sys.argv[2])
path = "models/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
model.eval()


def q4(t):
    w = t.detach().float().numpy()
    p, s = quantize_q4(w)
    return torch.from_numpy(dequantize_q4(p, s).astype(np.float32))


with torch.no_grad():
    for layer in model.model.layers:
        for mod in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                    layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
            mod.weight.copy_(q4(mod.weight))
    if "--keep-embed" not in sys.argv:   # on a device the edges are 4-bit too; in Scout's pool the Mac keeps them
        model.model.embed_tokens.weight.copy_(q4(model.model.embed_tokens.weight))   # tied: also the output layer
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tok.encode(text, add_special_tokens=False)])
    out = model.generate(ids, max_new_tokens=n, do_sample=False)
    print("REFERENCE:", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    if len(sys.argv) > 3 and sys.argv[3] != "--keep-embed":   # compare with the device's scores (scout_logits.mjs)
        import json
        dev = json.load(open(sys.argv[3]))
        print("same prompt tokens:", dev["ids"] == ids[0].tolist(), len(dev["ids"]), ids.shape[1])
        ref = model(ids).logits[0, -1].numpy()
        import base64
        f32 = lambda b: np.frombuffer(base64.b64decode(b), dtype="<f4")
        d = f32(dev["logits"])
        top = lambda v: [(int(i), round(float(v[i]), 3)) for i in np.argsort(-v)[:5]]
        print("ref top5 ", top(ref), [tok.decode([i]) for i, _ in top(ref)])
        print("dev top5 ", top(d), [tok.decode([i]) for i, _ in top(d)])
        print("max |diff|", float(np.abs(ref - d).max()), "ref range", float(ref.min()), float(ref.max()))
        ref0 = model(ids[:, :1]).logits[0, -1].numpy()
        d0 = f32(dev["logits0"])
        print("position-0 only: max |diff|", float(np.abs(ref0 - d0).max()), "argmax", int(ref0.argmax()), int(d0.argmax()))
