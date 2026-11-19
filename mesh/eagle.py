"""EAGLE-3 "translator" drafter (2026-11-19): a one-layer head someone else already
trained on Qwen3-14B's own outputs (AngelSlim/Qwen3-14B_eagle3). Instead of a
separate small model re-reading the words, it reads the 14B's internal state at
three points (inputs of layers 2, L//2, L-3) and turns that into the next words.

Weights (pytorch_model.bin, nn.Linear [out, in] layout):
    fc            3*H -> H     fuses the three taps
    midlayer.*    one llama decoder layer whose attention reads [embed ; hidden] (2*H)
    norm, lm_head H -> 32000 draft vocab;  d2t maps draft id -> target id (id + d2t[id])
Token embeddings come from the 14B itself.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .qwen3 import apply_rope, rms_norm, rope_tables


def tap_layers(n_layers: int) -> tuple[int, int, int]:
    """Layers whose INPUT the head reads (EAGLE-3 default: 2, L//2, L-3)."""
    return 2, n_layers // 2, n_layers - 3


class Eagle3:
    def __init__(self, model_dir: str, device: str = "mps", dtype=torch.float16):
        import json

        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        self.H = cfg["hidden_size"]
        self.nh = cfg["num_attention_heads"]
        self.kvh = cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim", self.H // self.nh)
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg.get("rope_theta", 1e6)
        self.device, self.dtype = device, dtype
        p = Path(model_dir)
        if (p / "model.safetensors").exists():
            from safetensors.torch import load_file
            sd = load_file(str(p / "model.safetensors"))
        else:
            sd = torch.load(str(p / "pytorch_model.bin"), map_location="cpu", weights_only=True)
        self.keys = sorted(sd)

        def g(name):
            if name in sd:
                return sd[name]
            hits = [k for k in sd if k.endswith("." + name)]   # e.g. "model." prefix
            if len(hits) == 1:
                return sd[hits[0]]
            raise KeyError(f"{name} not in {self.keys[:40]}")

        def w(t, dt=None):
            return t.to(device=device, dtype=dt or dtype)

        L = "midlayer."
        self.fc = w(g("fc.weight"))
        self.q = w(g(L + "self_attn.q_proj.weight"))
        self.k = w(g(L + "self_attn.k_proj.weight"))
        self.v = w(g(L + "self_attn.v_proj.weight"))
        self.o = w(g(L + "self_attn.o_proj.weight"))
        self.gate = w(g(L + "mlp.gate_proj.weight"))
        self.up = w(g(L + "mlp.up_proj.weight"))
        self.down = w(g(L + "mlp.down_proj.weight"))
        self.hidden_norm = w(g(L + "hidden_norm.weight"))
        self.in_norm = w(g(L + "input_layernorm.weight"))
        self.post_norm = w(g(L + "post_attention_layernorm.weight"))
        self.norm = w(g("norm.weight"))
        self.head = w(g("lm_head.weight"))
        self.d2t = g("d2t").to(device=device, dtype=torch.long)
        del sd
        # per-session KV of the one layer: session -> (k [n,kvh,hd], v [n,kvh,hd])
        self.kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    # ---------------------------------------------------------------- core
    def fuse(self, low, mid, high):
        """Three 14B taps [n, H] -> one hidden [n, H]."""
        x = torch.cat([low, mid, high], -1).to(self.dtype)
        return F.linear(x, self.fc)

    def layer(self, session: str, start: int, emb: torch.Tensor, hid: torch.Tensor):
        """emb, hid: [n, H] at positions start.. ; returns (out_hidden [n,H], logits_draft [n,V'])."""
        n = emb.shape[0]
        kv = self.kv.get(session)
        if kv is not None and kv[0].shape[0] > start:
            kv = (kv[0][:start], kv[1][:start])
        resid = hid.to(self.dtype)
        x = torch.cat([rms_norm(emb.to(self.dtype), self.in_norm, self.eps),
                       rms_norm(resid, self.hidden_norm, self.eps)], -1)
        q = F.linear(x, self.q).view(n, self.nh, self.hd)
        k = F.linear(x, self.k).view(n, self.kvh, self.hd)
        v = F.linear(x, self.v).view(n, self.kvh, self.hd)
        cos, sin = rope_tables(self.hd, torch.arange(start, start + n), self.theta,
                               self.device, self.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv is not None:
            k = torch.cat([kv[0], k], 0)
            v = torch.cat([kv[1], v], 0)
        self.kv[session] = (k, v)
        T = k.shape[0]
        G = self.nh // self.kvh
        qg = q.view(n, self.kvh, G, self.hd).float()
        sc = torch.einsum("nkgd,tkd->nkgt", qg, k.float()) / math.sqrt(self.hd)
        qpos = torch.arange(start, start + n, device=self.device)[:, None]
        mask = torch.arange(T, device=self.device)[None, :] > qpos
        sc = sc.masked_fill(mask[:, None, None, :], float("-inf"))
        att = torch.einsum("nkgt,tkd->nkgd", torch.softmax(sc, -1), v.float())
        h = resid + F.linear(att.reshape(n, -1).to(self.dtype), self.o)
        y = rms_norm(h, self.post_norm, self.eps)
        h = h + F.linear(F.silu(F.linear(y, self.gate)) * F.linear(y, self.up), self.down)
        logits = F.linear(rms_norm(h, self.norm, self.eps), self.head)
        return h, logits

    def to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids + self.d2t[draft_ids]

    def reset(self, session: str) -> None:
        self.kv.pop(session, None)

    def draft(self, session: str, pos: int, last_hidden: torch.Tensor, first_token: int,
              embed: torch.Tensor, k: int) -> list[int]:
        """Greedy chain of k guesses continuing from position pos (whose layer output
        is last_hidden and whose prediction is first_token)."""
        out = [first_token]
        h = last_hidden.view(1, -1)
        for i in range(k - 1):
            e = embed.index_select(0, torch.tensor([out[-1]], device=self.device))
            h, lg = self.layer(session, pos + 1 + i, e, h)
            out.append(int(self.to_target(lg[-1].argmax().view(1))[0]))
        return out
