"""Real Qwen3 decoder-block execution (CPU / CUDA / Metal via MPS).

This module is the single source of truth for block mathematics.  Workers use
`BlockRunner`; tests compare it against `transformers` as an independent oracle.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


class LoadError(ValueError):
    pass


@dataclass(frozen=True)
class Qwen3Config:
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    layers: int
    vocab: int
    rope_theta: float
    eps: float
    tie_embeddings: bool
    # mixture of experts (Qwen3-MoE, e.g. 30B-A3B); 0 = dense
    experts: int = 0
    experts_per_tok: int = 0
    moe_intermediate: int = 0
    norm_topk: bool = True

    @property
    def group(self) -> int:
        if self.heads % self.kv_heads:
            raise LoadError("heads must be divisible by kv_heads")
        return self.heads // self.kv_heads

    def bytes_per_layer(self, itemsize: int = 4) -> int:
        q = self.hidden * self.heads * self.head_dim
        k = self.hidden * self.kv_heads * self.head_dim
        v = k
        o = self.heads * self.head_dim * self.hidden
        if self.experts:
            mlp = self.experts * 3 * self.hidden * self.moe_intermediate + self.hidden * self.experts
            return (q + k + v + o + mlp) * itemsize
        gate = self.hidden * self.intermediate
        up = gate
        down = self.intermediate * self.hidden
        return (q + k + v + o + gate + up + down) * itemsize


def load_config(directory: str | Path) -> tuple[Qwen3Config, dict]:
    directory = Path(directory)
    raw = json.loads((directory / "config.json").read_text())
    if raw.get("model_type") not in ("qwen3", "qwen3_moe"):
        raise LoadError(f"unsupported model_type {raw.get('model_type')!r}")
    if raw.get("rope_scaling"):
        raise LoadError("rope_scaling is not implemented")
    hidden = int(raw["hidden_size"])
    heads = int(raw["num_attention_heads"])
    cfg = Qwen3Config(
        hidden=hidden,
        heads=heads,
        kv_heads=int(raw["num_key_value_heads"]),
        head_dim=int(raw.get("head_dim") or hidden // heads),
        intermediate=int(raw["intermediate_size"]),
        layers=int(raw["num_hidden_layers"]),
        vocab=int(raw["vocab_size"]),
        rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
        eps=float(raw.get("rms_norm_eps", 1e-6)),
        tie_embeddings=bool(raw.get("tie_word_embeddings", False)),
        experts=int(raw.get("num_experts") or raw.get("num_local_experts") or 0) if raw.get("model_type") == "qwen3_moe" else 0,
        experts_per_tok=int(raw.get("num_experts_per_tok") or 0),
        moe_intermediate=int(raw.get("moe_intermediate_size") or 0),
        norm_topk=bool(raw.get("norm_topk_prob", True)),
    )
    if cfg.experts and (int(raw.get("decoder_sparse_step", 1)) != 1 or raw.get("mlp_only_layers")):
        raise LoadError("only all-MoE layers are supported")
    return cfg, raw


class ShardReader:
    """Reads individual tensors from a HF safetensors checkpoint."""

    def __init__(self, directory: str | Path):
        from safetensors import safe_open

        self.root = Path(directory)
        index = self.root / "model.safetensors.index.json"
        if index.exists():
            self.mapping = json.loads(index.read_text())["weight_map"]
        else:
            files = sorted(self.root.glob("*.safetensors"))
            if len(files) != 1:
                raise LoadError("expected one .safetensors file or an index")
            with safe_open(str(files[0]), framework="pt", device="cpu") as f:
                self.mapping = {k: files[0].name for k in f.keys()}
        for name in self.mapping.values():
            if Path(name).name != name:
                raise LoadError(f"unsafe shard path {name!r}")

    def has(self, name: str) -> bool:
        return (name in self.mapping or self._awq_base(name) is not None
                or self._ct_base(name) is not None)

    def _ct_base(self, name: str):
        """compressed-tensors pack-quantized: `X.weight_packed/weight_scale/weight_shape`."""
        if name.endswith(".weight") and name not in self.mapping:
            base = name[: -len(".weight")]
            if base + ".weight_packed" in self.mapping:
                return base
        return None

    def q4_codes(self, name: str):
        """(codes int8 [rows, cols] in -8..7, scale float32 [rows, cols/group], group)
        straight from a compressed-tensors int4 checkpoint, or None."""
        from safetensors import safe_open

        base = self._ct_base(name)
        if base is None:
            return None
        parts = {}
        for key in ("weight_packed", "weight_scale", "weight_shape"):
            nm = f"{base}.{key}"
            if nm in self.mapping:
                with safe_open(str(self.root / self.mapping[nm]), framework="pt", device="cpu") as f:
                    parts[key] = f.get_tensor(nm)
        packed = parts["weight_packed"]
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        codes = (((packed.unsqueeze(-1) >> shifts) & 0xF).reshape(packed.shape[0], -1) - 8).to(torch.int8)
        if "weight_shape" in parts:
            rows, cols = (int(v) for v in parts["weight_shape"].tolist())
            codes = codes[:rows, :cols]
        scale = parts["weight_scale"].float()
        return codes, scale, codes.shape[1] // scale.shape[1]

    def _dequant_ct(self, base: str) -> torch.Tensor:
        """compressed-tensors int4, symmetric, per-group scales (e.g. the 30B-A3B
        2507 AWQ export): weight_packed [out, in/8] int32, 8 values per int32,
        lowest nibble first, stored as code+8; weight_scale [out, in/group].
        Returns float32 [out, in]."""
        from safetensors import safe_open

        parts = {}
        for key in ("weight_packed", "weight_scale", "weight_shape"):
            nm = f"{base}.{key}"
            if nm not in self.mapping:
                continue
            with safe_open(str(self.root / self.mapping[nm]), framework="pt", device="cpu") as f:
                parts[key] = f.get_tensor(nm)
        packed = parts["weight_packed"]
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        codes = ((packed.unsqueeze(-1) >> shifts) & 0xF).reshape(packed.shape[0], -1).float() - 8.0
        if "weight_shape" in parts:
            rows, cols = (int(v) for v in parts["weight_shape"].tolist())
            codes = codes[:rows, :cols]
        scale = parts["weight_scale"].float()
        group = codes.shape[1] // scale.shape[1]
        return codes * scale.repeat_interleave(group, 1)

    def _awq_base(self, name: str):
        """AWQ checkpoints store `X.qweight/qzeros/scales` instead of `X.weight`."""
        if name.endswith(".weight") and name not in self.mapping:
            base = name[: -len(".weight")]
            if base + ".qweight" in self.mapping:
                return base
        return None

    def get(self, name: str, dtype=torch.float32, device="cpu") -> torch.Tensor:
        from safetensors import safe_open

        awq = self._awq_base(name)
        if awq is not None:
            return self._dequant_awq(awq).to(device=device, dtype=dtype).contiguous()
        ct = self._ct_base(name)
        if ct is not None:
            return self._dequant_ct(ct).to(device=device, dtype=dtype).contiguous()
        if name not in self.mapping:
            raise LoadError(f"missing tensor {name}")
        with safe_open(str(self.root / self.mapping[name]), framework="pt", device="cpu") as f:
            tensor = f.get_tensor(name)
        if tensor.dtype == getattr(torch, "float8_e4m3fn", None):
            tensor = self._dequant_fp8(name, tensor)
        return tensor.to(device=device, dtype=dtype).contiguous()

    def _fp8_block(self) -> tuple[int, int]:
        """Block size from config.json quantization_config (Qwen: 128 x 128)."""
        if not hasattr(self, "_block"):
            self._block = (128, 128)
            try:
                q = json.loads((self.root / "config.json").read_text()).get(
                    "quantization_config") or {}
                if q.get("weight_block_size"):
                    self._block = tuple(int(v) for v in q["weight_block_size"])
            except (OSError, ValueError):
                pass
        return self._block

    def _dequant_fp8(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Qwen's FP8 checkpoints (e.g. Qwen3-14B-FP8): e4m3 weights plus one
        `weight_scale_inv` per 128x128 block. Widened to float32 here; the
        rest of the system then cuts and quantises it like any checkpoint."""
        from safetensors import safe_open

        scale_name = name + "_scale_inv"
        if scale_name not in self.mapping:
            raise LoadError(f"FP8 tensor {name} has no {scale_name}")
        with safe_open(str(self.root / self.mapping[scale_name]), framework="pt",
                       device="cpu") as f:
            scale = f.get_tensor(scale_name).float()
        rows, cols = tensor.shape
        block_r, block_c = self._fp8_block()
        full = scale.repeat_interleave(block_r, 0)[:rows].repeat_interleave(block_c, 1)[:, :cols]
        return tensor.float() * full


    def _dequant_awq(self, base: str) -> torch.Tensor:
        """AWQ GEMM 4-bit (e.g. Qwen3-32B-AWQ): qweight [in, out/8] int32,
        qzeros [in/g, out/8] int32, scales [in/g, out]. Returns float32
        [out, in], like a plain checkpoint's weight."""
        from safetensors import safe_open

        parts = {}
        for key in ("qweight", "qzeros", "scales"):
            with safe_open(str(self.root / self.mapping[f"{base}.{key}"]), framework="pt",
                           device="cpu") as f:
                parts[key] = f.get_tensor(f"{base}.{key}")
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])   # AWQ packs columns 0,2,4,6,1,3,5,7

        def unpack(t):
            v = (t.unsqueeze(-1) >> shifts) & 0xF          # [r, c/8, 8] in packed order
            return v[..., order].reshape(t.shape[0], -1)
        w = unpack(parts["qweight"]).float()
        z = unpack(parts["qzeros"]).float()
        scales = parts["scales"].float()
        group = w.shape[0] // scales.shape[0]
        w = (w - z.repeat_interleave(group, 0)) * scales.repeat_interleave(group, 0)
        return w.t()


import threading as _threading

# One thread at a time on the Mac's GPU: several chats run at once (throughput
# mode) and PyTorch's MPS backend is not safe to drive from many threads.
GPU_LOCK = _threading.RLock()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested not in ("cpu", "mps", "cuda"):
        raise ValueError(f"invalid device {requested!r}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal (MPS) is not available")
    return torch.device(requested)


def device_label(device: torch.device) -> str:
    if device.type == "mps":
        return "apple-metal"
    if device.type == "cuda":
        return f"cuda:{torch.cuda.get_device_name(device)}"
    return "cpu"


PROJ_KEYS = ("q", "k", "v", "o", "gate", "up", "down")
NORM_KEYS = ("in_norm", "post_norm", "q_norm", "k_norm")


def load_blocks(directory, cfg: Qwen3Config, start: int, end: int,
                dtype=torch.float32, device="cpu") -> list[dict]:
    """Load complete decoder blocks [start, end) as row-major [in, out] weights."""
    if not 0 <= start < end <= cfg.layers:
        raise LoadError(f"invalid layer interval [{start}, {end})")
    reader = ShardReader(directory)
    device = resolve_device(device) if isinstance(device, str) else device
    blocks = []
    for i in range(start, end):
        p = f"model.layers.{i}."
        a = p + "self_attn."
        m = p + "mlp."
        names = {
            "q": a + "q_proj.weight",
            "k": a + "k_proj.weight",
            "v": a + "v_proj.weight",
            "o": a + "o_proj.weight",
            "gate": m + "gate_proj.weight",
            "up": m + "up_proj.weight",
            "down": m + "down_proj.weight",
            "in_norm": p + "input_layernorm.weight",
            "post_norm": p + "post_attention_layernorm.weight",
            "q_norm": a + "q_norm.weight",
            "k_norm": a + "k_norm.weight",
        }
        if cfg.experts:
            for key in ("gate", "up", "down"):
                names.pop(key)
        block = {}
        for key, name in names.items():
            tensor = reader.get(name, dtype=dtype, device=device)
            if key in PROJ_KEYS:
                tensor = tensor.t().contiguous()
            block[key] = tensor
        if cfg.experts:
            block["router"] = reader.get(m + "gate.weight", dtype=dtype, device=device).t().contiguous()
            block["experts"] = [
                tuple(reader.get(f"{m}experts.{e}.{nm}_proj.weight", dtype=dtype,
                                 device=device).t().contiguous() for nm in ("gate", "up", "down"))
                for e in range(cfg.experts)]
        blocks.append(block)
    return blocks


def moe_mlp(cfg: Qwen3Config, w: dict, y: torch.Tensor) -> torch.Tensor:
    """Qwen3-MoE feed-forward: softmax router, top-k experts per row, (renormalised)
    weighted sum of the chosen experts' SwiGLU outputs. y: [n, hidden]."""
    probs = torch.softmax(_mm(y, w["router"]).float(), dim=-1)
    top_p, top_i = torch.topk(probs, cfg.experts_per_tok, dim=-1)
    if cfg.norm_topk:
        top_p = top_p / top_p.sum(-1, keepdim=True)
    out = torch.zeros_like(y, dtype=torch.float32)
    for e in torch.unique(top_i).tolist():
        rows, slot = (top_i == e).nonzero(as_tuple=True)
        g, u, d = w["experts"][e]
        ye = y[rows]
        h = _mm(F.silu(_mm(ye, g)) * _mm(ye, u), d)
        out.index_add_(0, rows, h.float() * top_p[rows, slot].unsqueeze(1))
    return out.to(y.dtype)


def load_edges(directory, cfg: Qwen3Config, dtype=torch.float32, device="cpu"):
    """Embedding, final norm and LM head (tied for the 0.6B checkpoint)."""
    reader = ShardReader(directory)
    device = resolve_device(device) if isinstance(device, str) else device
    embed = reader.get("model.embed_tokens.weight", dtype=dtype, device=device)
    norm = reader.get("model.norm.weight", dtype=dtype, device=device)
    if cfg.tie_embeddings or not reader.has("lm_head.weight"):
        head = embed
    else:
        head = reader.get("lm_head.weight", dtype=dtype, device=device)
    return embed, norm, head


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Reductions run in float32 so bfloat16/f16 workers stay numerically stable.
    xf = x.float()
    scale = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * scale).to(x.dtype) * weight


def rope_tables(head_dim: int, positions: torch.Tensor, theta: float,
                device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """rotate_half layout: out[i] = x[i]*cos - x[i+d/2]*sin (HF convention).

    Tables are built on the CPU in float32 because Metal has no float64, then
    moved to the worker device.
    """
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = positions.detach().to("cpu", torch.float32).unsqueeze(1) * inv.unsqueeze(0)
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1)
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1)
    return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)


class Int8Weight:
    """A projection kept as int8 values + one scale per output column ([in, out],
    the layout BlockRunner multiplies by). Half the memory of float16; the
    product is (x @ int8) * scale, the same int8 model the browsers run."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        self.q = q            # int8 [in, out]
        self.scale = scale    # [out], compute dtype

    def mm(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.q.to(x.dtype)) * self.scale

    def to(self, device=None, dtype=None):
        """Same interface as a tensor: the int8 values stay int8."""
        return Int8Weight(self.q.to(device=device),
                          self.scale.to(device=device, dtype=dtype or self.scale.dtype))


class Int4Weight:
    """A projection as Q4 (the same 4-bit groups the devices get), run with
    PyTorch's packed int4 kernel: ~1 ms for a 17408x5120 matrix on an M3, faster
    than float16 at ~0.28 of its memory. Built from mesh.shard.quantize_q4."""

    GROUP = 64

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor, device):
        # quantize_q4 puts weight 2i in the low nibble; torch's packer wants it
        # in the high one
        swapped = ((packed & 15) << 4) | (packed >> 4)
        self.packed = torch._convert_weight_to_int4pack(swapped.to(device), 2)
        out, groups = scale.shape
        sz = torch.zeros(groups, out, 2, dtype=torch.float16, device=device)
        sz[:, :, 0] = scale.t().to(device=device, dtype=torch.float16)
        self.scales_zeros = sz           # value = (nibble - 8) * scale + 0

    def mm(self, x: torch.Tensor) -> torch.Tensor:
        y = torch._weight_int4pack_mm(x.to(torch.float16), self.packed, self.GROUP,
                                      self.scales_zeros)
        return y.to(x.dtype)

    def to(self, device=None, dtype=None):
        return self                      # built on its device; nothing to convert


def _mm(x: torch.Tensor, w) -> torch.Tensor:
    return w.mm(x) if isinstance(w, (Int8Weight, Int4Weight)) else x @ w


class BlockRunner:
    """Holds a contiguous range of complete Qwen3 blocks plus per-session KV."""

    def __init__(self, cfg: Qwen3Config, blocks: list[dict], start: int,
                 device="cpu", dtype=torch.float32, max_sessions: int = 8,
                 max_context: int = 4096):
        self.cfg = cfg
        self.start = start
        self.end = start + len(blocks)
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.dtype = dtype
        def mv(v):
            if isinstance(v, list):
                return [tuple(mv(t) for t in e) for e in v]
            return v.to(device=self.device, dtype=dtype)
        self.blocks = [{k: mv(v) for k, v in b.items()} for b in blocks]
        self.max_sessions = max_sessions
        self.max_context = max_context
        self.kv: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.layers_executed = 0   # block invocations
        self.layer_tokens = 0      # layer x token work units
        self.tokens_processed = 0

    # -- session management -------------------------------------------------
    @property
    def session_count(self) -> int:
        return len(self.kv)

    def reset(self, session: str) -> None:
        self.kv.pop(session, None)

    def truncate(self, session: str, keep: int) -> int:
        """Rewinds a session's KV cache to `keep` positions (speculation rollback)."""
        state = self.kv.get(session)
        if state is None:
            if keep != 0:
                raise ValueError("cannot truncate a session that has no cache")
            return 0
        have = state[0][0].shape[1]
        if not 0 <= keep <= have:
            raise ValueError(f"cannot truncate {have} positions to {keep}")
        if keep == have:
            return keep
        for index, (keys, values) in enumerate(state):
            state[index] = (keys[:, :keep, :].contiguous(), values[:, :keep, :].contiguous())
        return keep

    def fork(self, src: str, dst: str, keep: int) -> None:
        """dst := the first `keep` positions of src (a spare lane for a second guess)."""
        state = self.kv.get(src)
        if not state:
            self.kv.pop(dst, None)
            return
        keep = min(keep, state[0][0].shape[1])
        self.kv[dst] = [(k[:, :keep, :].clone(), v[:, :keep, :].clone()) for k, v in state]

    def session_positions(self, session: str) -> int:
        state = self.kv.get(session)
        return 0 if not state else state[0][0].shape[1]

    # -- maths --------------------------------------------------------------
    def forward(self, session: str, start_pos: int, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        hd = cfg.head_dim
        if x.dim() != 2 or x.shape[1] != cfg.hidden:
            raise ValueError(f"activation must be [n,{cfg.hidden}], got {tuple(x.shape)}")
        n = x.shape[0]
        # Activations arrive as float32 over the wire; match the weight dtype.
        x = x.to(self.device, self.dtype)
        if start_pos < 0 or start_pos + n > self.max_context:
            raise ValueError("position outside context window")
        if session not in self.kv:
            if len(self.kv) >= self.max_sessions:
                raise ValueError("session limit reached")
            self.kv[session] = [
                (torch.zeros(cfg.kv_heads, 0, hd, device=self.device, dtype=self.dtype),
                 torch.zeros(cfg.kv_heads, 0, hd, device=self.device, dtype=self.dtype))
                for _ in self.blocks
            ]
        state = self.kv[session]
        if state[0][0].shape[1] != start_pos:
            raise ValueError(
                f"KV position mismatch: cache holds {state[0][0].shape[1]}, got {start_pos}"
            )

        positions = torch.arange(start_pos, start_pos + n, device=self.device)
        cos, sin = rope_tables(hd, positions, cfg.rope_theta, self.device, self.dtype)
        # Causal mask over [n, start_pos + n]; rows attend up to their own index.
        total = start_pos + n
        allowed = torch.arange(total, device=self.device).unsqueeze(0) <= (
            start_pos + torch.arange(n, device=self.device)
        ).unsqueeze(1)
        mask = torch.zeros(n, total, device=self.device, dtype=self.dtype)
        mask = mask.masked_fill(~allowed, torch.finfo(self.dtype).min)

        for index, w in enumerate(self.blocks):
            y = rms_norm(x, w["in_norm"], cfg.eps)
            q = _mm(y, w["q"]).reshape(n, cfg.heads, hd)
            k = _mm(y, w["k"]).reshape(n, cfg.kv_heads, hd)
            v = _mm(y, w["v"]).reshape(n, cfg.kv_heads, hd)
            q = apply_rope(rms_norm(q, w["q_norm"], cfg.eps), cos, sin)
            k = apply_rope(rms_norm(k, w["k_norm"], cfg.eps), cos, sin)

            past_k, past_v = state[index]
            ks = torch.cat([past_k, k.transpose(0, 1)], dim=1)   # [kv, total, hd]
            vs = torch.cat([past_v, v.transpose(0, 1)], dim=1)
            state[index] = (ks, vs)

            group = cfg.group
            qg = q.reshape(n, cfg.kv_heads, group, hd)
            scores = torch.einsum("nkgd,ktd->nkgt", qg, ks) / math.sqrt(hd)
            scores = scores + mask[:, None, None, :]
            probs = torch.softmax(scores.float(), dim=-1).to(self.dtype)
            att = torch.einsum("nkgt,ktd->nkgd", probs, vs).reshape(n, cfg.heads * hd)
            x = x + _mm(att, w["o"])

            y = rms_norm(x, w["post_norm"], cfg.eps)
            if "experts" in w:
                x = x + moe_mlp(cfg, w, y)
            else:
                gate = _mm(y, w["gate"])
                up = _mm(y, w["up"])
                x = x + _mm(F.silu(gate) * up, w["down"])

        self.layers_executed += len(self.blocks)
        self.layer_tokens += len(self.blocks) * n
        self.tokens_processed += n
        return x

    def edge_forward(self, embed, norm, head, token_ids: torch.Tensor) -> torch.Tensor:
        """Embedding + final norm + LM head, used by the coordinator."""
        hidden = embed[token_ids]
        x = rms_norm(hidden, norm, self.cfg.eps)
        return x.float() @ head.float().t()

    def stats(self) -> dict:
        return {
            "layers": [self.start, self.end],
            "layer_count": self.end - self.start,
            "device": device_label(self.device),
            "torch_device": self.device.type,
            "dtype": str(self.dtype).replace("torch.", ""),
            "layers_executed": self.layers_executed,
            "layer_tokens": self.layer_tokens,
            "tokens_processed": self.tokens_processed,
            "active_sessions": self.session_count,
        }
