"""Mixture-of-experts end to end on a tiny random Qwen3-MoE (2026-11-19).

    PYTHONPATH=. .venv/bin/python scripts/moe_sim.py

Builds a 4-layer, 16-expert (top 4) Qwen3-MoE with the real Qwen tokenizer, runs
the host with one simulated device (the REAL page code, CPU engine) holding some
layers and the Mac the rest, and checks the answer against a pure-Python
reference using the same 4-bit weights.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def build_tiny(d: Path) -> None:
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(3)
    hc = Qwen3MoeConfig(vocab_size=151936, hidden_size=128, intermediate_size=256,
                        moe_intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=32, num_experts=16,
                        num_experts_per_tok=4, norm_topk_prob=True, decoder_sparse_step=1,
                        mlp_only_layers=[], tie_word_embeddings=False, rope_theta=1000000.0,
                        max_position_embeddings=4096, bos_token_id=151643, eos_token_id=151645)
    m = Qwen3MoeForCausalLM(hc).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
            elif "lm_head" in name:
                p.normal_(0, 0.6)          # peaky logits: fp16 vs fp32 cannot flip a word
            else:
                p.normal_(0, 0.08)
    m.save_pretrained(d, safe_serialization=True)
    cfgj = json.loads((d / "config.json").read_text())
    cfgj["num_experts"] = cfgj.get("num_experts") or cfgj.get("num_local_experts")
    (d / "config.json").write_text(json.dumps(cfgj, indent=1))
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "generation_config.json"):
        src = ROOT / "models/Qwen3-0.6B" / f
        if src.exists():
            shutil.copy(src, d / f)


def reference(d: Path, prompt: str, n: int) -> list[int]:
    from mesh.gpucheck import dequantized_blocks
    from mesh.qwen3 import BlockRunner, load_config, load_edges, rms_norm
    from transformers import AutoTokenizer

    cfg, _ = load_config(d)
    blocks = dequantized_blocks(str(d), 0, cfg.layers, dtype=torch.float32, device="cpu", bits=4)
    r = BlockRunner(cfg, blocks, 0)
    embed, norm, head = load_edges(str(d), cfg)
    # the coordinator keeps the embedding and head in bfloat16: round the same way
    # (a random tiny MoE is hair-trigger -- this alone flips an expert choice)
    embed, head = embed.bfloat16().float(), head.bfloat16().float()
    tok = AutoTokenizer.from_pretrained(str(d))
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                     add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
    out = []
    h = r.forward("s", 0, embed[torch.tensor(ids)])
    for i in range(n):
        nxt = int(torch.nn.functional.linear(rms_norm(h[-1:], norm, cfg.eps), head).argmax())
        out.append(nxt)
        if nxt == 151645:
            break
        h = r.forward("s", len(ids) + i, embed[torch.tensor([nxt])])
    return out


def main() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import simfleet as sf

    d = Path(tempfile.mkdtemp(prefix="tinymoe-"))
    build_tiny(d)
    prompt, n = "Write two sentences about the ocean.", 24
    ref = reference(d, prompt, n)
    print("reference ids", ref[:12], "...", flush=True)
    sf.MODEL = str(d)
    r = sf.Run("moe", workers=1, mac_max=2, extra=("--bits", "4", "--mac-int8"))
    ok = True
    try:
        r.sim("a", probe={"ms_per_layer": 5, "kind": "ios"})
        r.wait("chat_ready", timeout=240)
        pipe = [e for e in r.events() if e.get("event") == "pipeline"][-1]
        print("pipeline", pipe["stages"], flush=True)
        import urllib.request
        req = urllib.request.Request(sf.HOST + "/chat", method="POST",
                                     data=json.dumps({"prompt": prompt, "max_tokens": n}).encode())
        urllib.request.urlopen(req, timeout=600).read()
        done = [e for e in r.events() if e.get("event") == "chat_done"][-1]
        got = done["token_ids"]
        ok = got == ref[:len(got)] and len(got) >= min(len(ref), n) - 1
        print("mesh ids     ", got[:12], "...", flush=True)
        print("MATCH" if ok else "DIFFER", f"({sum(a == b for a, b in zip(got, ref))}/{len(ref)} same)")
    finally:
        r.stop()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
