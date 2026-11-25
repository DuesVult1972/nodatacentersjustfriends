"""Coordinator: owns the session, tokenizer, sampling and the layer pipeline.

A coordinator is also a worker: nodes listed with ``"local": true`` execute their
layer range in-process, so the requesting device contributes compute too.
"""
from __future__ import annotations

import secrets
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .qwen3 import GPU_LOCK

from .protocol import Connection, RemoteError, connect, hello
from .qwen3 import (BlockRunner, Qwen3Config, load_blocks, load_config, load_edges,
                    resolve_device)


class PlanError(ValueError):
    pass


class VerificationError(RuntimeError):
    """A worker's activations disagreed with its replica's."""

    def __init__(self, message: str, stage_name: str):
        super().__init__(message)
        self.stage_name = stage_name


@dataclass
class NodeSpec:
    name: str
    host: str = "127.0.0.1"
    port: int = 9100
    token: str = ""
    layers: tuple[int, int] | None = None
    local: bool = False
    device: str = "cpu"
    dtype: str = "float32"
    standby: bool = False
    latency_ms: float = 0.0
    model_id: str = "default"
    weight: float = 1.0
    memory_gb: float = 0.0

    @classmethod
    def from_dict(cls, raw: dict) -> "NodeSpec":
        layers = raw.get("layers")
        if layers is not None:
            layers = (int(layers[0]), int(layers[1]))
        return cls(
            name=str(raw["name"]),
            host=str(raw.get("host", "127.0.0.1")),
            port=int(raw.get("port", 9100)),
            token=str(raw.get("token", "")),
            layers=layers,
            local=bool(raw.get("local", False)),
            device=str(raw.get("device", "cpu")),
            dtype=str(raw.get("dtype", "float32")),
            standby=bool(raw.get("standby", False)),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            model_id=str(raw.get("model_id", "default")),
            weight=float(raw.get("weight", 1.0)),
            memory_gb=float(raw.get("memory_gb", 0.0)),
        )


def plan_layers(cfg: Qwen3Config, weights: list[float]) -> list[tuple[int, int]]:
    """Split every layer into contiguous ranges proportional to ``weights``."""
    if not weights or any(w <= 0 for w in weights):
        raise PlanError("weights must be positive")
    total = sum(weights)
    ranges, used = [], 0
    for index, weight in enumerate(weights):
        if index == len(weights) - 1:
            end = cfg.layers
        else:
            end = used + max(1, int(round(cfg.layers * weight / total)))
            end = min(end, cfg.layers - (len(weights) - index - 1))
        ranges.append((used, end))
        used = end
    if used != cfg.layers:
        raise PlanError("planner failed to cover all layers")
    return ranges


class StreamText:
    """Turns tokens into text pieces that never split a character.

    One emoji or accented letter can span several tokens; decoding each token on
    its own streams replacement characters (\ufffd) instead. This decodes the
    whole answer so far and hands out only the new, complete part.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens: list[int] = []
        self.sent = ""

    def push(self, token: int) -> str:
        self.tokens.append(token)
        full = self.tokenizer.decode(self.tokens, skip_special_tokens=True)
        if full.endswith("\ufffd"):
            return ""                      # wait for the rest of the character
        piece, self.sent = full[len(self.sent):], full
        return piece


def session_id() -> str:
    return uuid.uuid4().hex


class Stage:
    """One contiguous layer range, either in-process or on a remote peer."""

    def __init__(self, spec: NodeSpec, layers: tuple[int, int], cfg: Qwen3Config):
        self.spec = spec
        self.layers = layers
        self.cfg = cfg
        self.runner: BlockRunner | None = None
        self.conn: Connection | None = None
        self.info: dict = {}
        self.standby_conn: Connection | None = None
        self.standby_spec: NodeSpec | None = None
        self.recovered = 0
        self.last_ms = 0.0
        self.verified_tokens = 0
        self.max_verify_diff = 0.0
        self.mismatches = 0
        self.quarantined = False
        self.verify_tolerance = 0.02
        self.replaced_from: str | None = None

    # -- lifecycle ----------------------------------------------------------
    def open(self, model_dir) -> None:
        if self.spec.local:
            dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                     "float16": torch.float16}[self.spec.dtype]
            start, end = self.layers
            blocks = load_blocks(model_dir, self.cfg, start, end, dtype=dtype,
                                 device=self.spec.device)
            self.runner = BlockRunner(self.cfg, blocks, start,
                                      device=self.spec.device, dtype=dtype)
            self.info = dict(self.runner.stats(), name=self.spec.name,
                             transport="in-process")
            return
        self.conn = connect(self.spec.host, self.spec.port)
        self.info = hello(self.conn, self.spec.token)
        hosted = self.info.get("models", {})
        if hosted and self.spec.model_id not in hosted:
            raise PlanError(
                f"worker {self.spec.name} does not host model {self.spec.model_id!r} "
                f"(has {sorted(hosted)})")
        if hosted:
            remote_layers = tuple(hosted[self.spec.model_id].get("layers", ()))
        else:
            remote_layers = tuple(self.info.get("layers", ()))
        if remote_layers != self.layers:
            raise PlanError(
                f"worker {self.spec.name} reports layers {remote_layers}, "
                f"plan expects {self.layers}"
            )
        self.info["transport"] = "tcp"

    def attach_standby(self, spec: NodeSpec, conn: Connection, info: dict) -> None:
        self.standby_conn = conn
        self.standby_spec = spec
        self.info["standby"] = {"name": spec.name, "device": info.get("device"),
                                "host": spec.host, "port": spec.port}

    # -- execution ----------------------------------------------------------
    def _remote_forward(self, conn: Connection, token: str, session: str, start: int,
                        x: torch.Tensor) -> torch.Tensor:
        # Artificial one-way delay per direction, used to model WAN latency.
        half = self.spec.latency_ms / 2000.0
        if half:
            time.sleep(half)
        hidden = self.cfg.hidden
        n = x.shape[0]
        blob = np.ascontiguousarray(
            x.detach().to("cpu", torch.float32).numpy(), dtype="<f4"
        ).tobytes()
        reply, payload = conn.request(
            {"op": "forward", "session": session, "start": start, "n": n,
             "dtype": "f4", "token": token, "hidden": hidden,
             "model": self.spec.model_id}, blob)
        if len(payload) != n * hidden * 4:
            raise RemoteError(
                f"worker returned {len(payload)} bytes, expected {n * hidden * 4}")
        self.last_ms = float(reply.get("ms", 0.0))
        if half:
            time.sleep(half)
        array = np.frombuffer(payload, dtype="<f4").reshape(n, hidden)
        return torch.from_numpy(array.copy())

    def forward(self, session: str, start: int, x: torch.Tensor,
                mirror: bool = False) -> torch.Tensor:
        if self.runner is not None:
            begin = time.perf_counter()
            out = self.runner.forward(session, start, x)
            self.last_ms = (time.perf_counter() - begin) * 1000.0
            # The pipeline speaks CPU float32 activations; local Metal work
            # happens inside the runner and the result comes back to the host.
            out = out.to("cpu")
        else:
            if self.conn is None:
                raise ConnectionError(f"stage {self.spec.name} is offline")
            out = self._remote_forward(self.conn, self.spec.token, session, start, x)

        if mirror and self.standby_conn is not None and self.standby_spec is not None:
            shadow = self._remote_forward(self.standby_conn, self.standby_spec.token,
                                          session, start, x)
            diff = float((shadow - out).abs().max())
            scale = float(out.abs().max()) + 1e-6
            relative = diff / scale
            self.verified_tokens += int(x.shape[0])
            self.max_verify_diff = max(self.max_verify_diff, relative)
            if relative > self.verify_tolerance:
                self.mismatches += 1
                self.quarantined = True
                raise VerificationError(
                    f"{self.spec.name} disagrees with its replica "
                    f"(relative {relative:.4f} > {self.verify_tolerance})",
                    self.spec.name)
        return out

    def reset(self, session: str) -> None:
        if self.runner is not None:
            self.runner.reset(session)
            return
        if self.conn is None:
            return
        self.conn.request({"op": "reset", "session": session, "token": self.spec.token,
                           "model": self.spec.model_id})

    def truncate(self, session: str, keep: int) -> None:
        """Roll back a session to `keep` positions (speculation rejected drafts)."""
        if self.runner is not None:
            self.runner.truncate(session, keep)
            return
        if self.conn is None:
            return
        self.conn.request({"op": "truncate", "session": session, "keep": keep,
                           "token": self.spec.token, "model": self.spec.model_id})

    def worker_stats(self) -> dict:
        if self.runner is not None:
            return dict(self.runner.stats(), name=self.spec.name,
                        transport="in-process", model=self.spec.model_id)
        if self.conn is None:
            raise ConnectionError(f"stage {self.spec.name} is offline")
        reply, _ = self.conn.request({"op": "stats", "session": "-",
                                      "token": self.spec.token,
                                      "model": self.spec.model_id})
        data = reply["stats"]
        data.setdefault("model", self.spec.model_id)
        return data

    def alive(self) -> bool:
        try:
            self.worker_stats()
            return True
        except Exception:  # noqa: BLE001 - liveness probe treats any error as dead
            return False

    def failover(self) -> bool:
        """Promote a standby replica holding the same layer range."""
        if self.conn is not None:
            self.conn.close()
        if self.standby_conn is None or self.standby_spec is None:
            self.conn = None
            return False
        self.replaced_from = self.spec.name
        self.spec = self.standby_spec
        self.conn = self.standby_conn
        self.standby_conn = None
        self.standby_spec = None
        self.info.pop("standby", None)
        self.recovered += 1
        return True

    def close(self) -> None:
        for conn in (self.conn, self.standby_conn):
            if conn is not None:
                conn.close()
        self.conn = None

    def describe(self) -> dict:
        return {
            "name": self.spec.name,
            "model": self.spec.model_id,
            "layers": list(self.layers),
            "layer_count": self.layers[1] - self.layers[0],
            "device": self.info.get("device", "unknown"),
            "transport": self.info.get("transport", "tcp"),
            "host": self.spec.host,
            "port": self.spec.port,
            "standby": (None if self.standby_spec is None else
                        {"name": self.standby_spec.name, "host": self.standby_spec.host,
                         "port": self.standby_spec.port}),
            "latency_ms": self.spec.latency_ms,
            "replaced_from": self.replaced_from,
            "recoveries": self.recovered,
        }


class Pipeline:
    def __init__(self, cfg: Qwen3Config, stages: list[Stage]):
        self.cfg = cfg
        self.stages = stages
        # Shadow verification: 0 disables it; >0 mirrors every token through the
        # standby replica so a dishonest or broken primary is caught immediately.
        self.verify_every = 0

    @classmethod
    def from_spec(cls, model_dir: str | Path, nodes: list[NodeSpec]) -> "Pipeline":
        cfg, _ = load_config(model_dir)
        primary = sorted([n for n in nodes if not n.standby],
                         key=lambda node: (node.layers or (1 << 30, 0))[0])
        if not primary:
            raise PlanError("no primary nodes")
        stages, cursor = [], 0
        for node in primary:
            if node.layers is None:
                raise PlanError(f"node {node.name} missing layer assignment")
            start, end = node.layers
            if start != cursor:
                raise PlanError(f"layer gap/overlap at {start} (expected {cursor}) for {node.name}")
            stages.append(Stage(node, (start, end), cfg))
            cursor = end
        if cursor != cfg.layers:
            raise PlanError(f"plan covers {cursor} of {cfg.layers} layers")
        models = {node.model_id for node in primary}
        if len(models) > 1:
            raise PlanError(f"one pipeline must serve one model, got {sorted(models)}")
        pipeline = cls(cfg, stages)
        for stage in stages:
            stage.open(model_dir)
        for node in nodes:
            if not node.standby:
                continue
            target = next((s for s in stages if s.layers == node.layers), None)
            if target is None:
                raise PlanError(f"standby {node.name} has no matching primary range")
            conn = connect(node.host, node.port)
            info = hello(conn, node.token)
            if tuple(info.get("layers", ())) != node.layers:
                raise PlanError(f"standby {node.name} reports wrong layers")
            target.attach_standby(node, conn, info)
        return pipeline

    def forward(self, session: str, start: int, x: torch.Tensor) -> torch.Tensor:
        mirror = self.verify_every > 0
        for stage in self.stages:
            x = stage.forward(session, start, x, mirror=mirror)
        return x

    def reset(self, session: str) -> None:
        for stage in self.stages:
            try:
                stage.reset(session)
            except (RemoteError, ConnectionError, OSError):
                pass

    def truncate(self, session: str, keep: int) -> None:
        for stage in self.stages:
            stage.truncate(session, keep)

    def recover(self, suspect: str | None = None) -> list[str]:
        """Promote standbys for dead stages and for an explicitly suspect peer.

        Returns "primary->replacement" strings for every peer that was replaced.
        """
        replaced = []
        for stage in self.stages:
            accused = suspect is not None and stage.spec.name == suspect
            if not accused and stage.alive():
                continue
            name = stage.spec.name
            if stage.failover():
                replaced.append(f"{name}->{stage.spec.name}")
        return replaced

    def healthy(self) -> bool:
        return all(stage.alive() for stage in self.stages)

    def stats(self) -> list[dict]:
        out = []
        for stage in self.stages:
            try:
                data = stage.worker_stats()
            except (RemoteError, ConnectionError, OSError) as exc:
                data = {"name": stage.spec.name, "error": str(exc)}
            data["recoveries"] = stage.recovered
            data["last_ms"] = round(stage.last_ms, 3)
            data["verified_tokens"] = stage.verified_tokens
            data["verify_max_rel_diff"] = round(stage.max_verify_diff, 5)
            data["mismatches"] = stage.mismatches
            data["quarantined"] = stage.quarantined
            out.append(data)
        return out

    def plan(self) -> list[dict]:
        return [stage.describe() for stage in self.stages]

    def close(self) -> None:
        for stage in self.stages:
            stage.close()

    @property
    def total_layers(self) -> int:
        return sum(end - start for start, end in (s.layers for s in self.stages))



class DraftModel:
    """Cheap local proposer for speculative decoding.

    The draft is the first N layers of the same checkpoint with the same
    embedding and LM head — an early-exit model. It shares weights (no extra
    download) and costs N/28 of a full forward pass.
    """

    def __init__(self, model_dir, cfg: Qwen3Config, layers: int, device, dtype,
                 embed, norm, head):
        if not 0 < layers < cfg.layers:
            raise PlanError(f"draft layers must be in 1..{cfg.layers - 1}")
        blocks = load_blocks(model_dir, cfg, 0, layers, dtype=dtype, device=device)
        self.runner = BlockRunner(cfg, blocks, 0, device=device, dtype=dtype)
        self.cfg = cfg
        self.layers = layers
        self.embed = embed
        self.norm = norm
        self.head = head  # [vocab, hidden] float32
        self.forwarded = 0

    def reset(self, session: str) -> None:
        self.runner.reset(session)

    def truncate(self, session: str, keep: int) -> None:
        self.runner.truncate(session, keep)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        x = hidden.float()
        normed = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.eps)) * self.norm.float()
        return normed @ self.head.float().t()

    def prefill(self, session: str, ids: list[int]) -> torch.Tensor:
        index = torch.tensor(ids, device=self.runner.device)
        hidden = self.embed.index_select(0, index).to(self.runner.dtype)
        self.forwarded += len(ids)
        return self.logits(self.runner.forward(session, 0, hidden))

    def step(self, session: str, position: int, token: int) -> torch.Tensor:
        x = self.embed[token].reshape(1, -1).to(self.runner.device)
        self.forwarded += 1
        return self.logits(self.runner.forward(session, position, x))[-1]


def sample(logits: torch.Tensor, temperature: float, top_p: float,
           generator: torch.Generator | None = None) -> int:
    logits = logits.float().flatten()
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    if 0 < top_p < 1:
        ordered, index = torch.sort(logits, descending=True)
        probs = torch.softmax(ordered, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        keep = cumulative - probs < top_p
        keep[0] = True
        filtered = torch.full_like(logits, float("-inf"))
        filtered[index[keep]] = logits[index[keep]]
        logits = filtered
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


@dataclass
class GenerationResult:
    text: str
    tokens: list[int]
    prompt_tokens: int = 0
    trace: list[dict] = field(default_factory=list)
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    worker_stats: list[dict] = field(default_factory=list)
    recovered: list[str] = field(default_factory=list)
    session: str = ""
    speculation: dict = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float:
        generated = max(1, len(self.tokens) - self.prompt_tokens)
        return generated / (self.decode_ms / 1000.0) if self.decode_ms else 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "tokens": self.tokens,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": len(self.tokens) - self.prompt_tokens,
            "prefill_ms": round(self.prefill_ms, 3),
            "decode_ms": round(self.decode_ms, 3),
            "tokens_per_second": round(self.tokens_per_second, 3),
            "recovered": self.recovered,
            "session": self.session,
            "speculation": self.speculation,
            "plan": self.worker_stats,
            "trace": self.trace,
        }


class Coordinator:
    def __init__(self, model_dir: str | Path, pipeline: Pipeline, device: str = "cpu",
                 dtype=torch.float32, draft_layers: int = 0, head_f32: bool = True):
        self.model_dir = str(model_dir)
        self.cfg = pipeline.cfg
        self.pipeline = pipeline
        self.device = resolve_device(device)
        self.dtype = dtype
        # Embedding and output head stay in bfloat16, the checkpoint's own
        # precision, so nothing is lost: rows are widened to float32 when used.
        # In float32 (plus a transposed float32 copy of the head) they took
        # 7.5 GB for Qwen3-8B, which left the Mac room for only ~16 layers.
        edge_dtype = torch.bfloat16 if dtype == torch.float32 else dtype
        embed, norm, head = load_edges(model_dir, self.cfg, dtype=edge_dtype, device=self.device)
        self.embed, self.norm, self.head = embed, norm, head
        # bfloat16 heads stay [vocab, hidden]: a block of vocab ROWS is one
        # contiguous read. (A block of columns of a transposed copy made MPS copy
        # the whole 1.2 GB head per block: ~6 GB swings per token on 8B, 11-17.)
        self.head_matrix = head if head.dtype != torch.float32 else head.t().contiguous()
        # 11-25: the bf16 head widened block by block on every word cost ~34 ms of a 216 ms
        # crew token on the Mac; one float32 copy (~1.2 GB for a 151k x 2048 head) gives
        # bit-identical logits in ~13 ms. NODATACENTERSJUSTFRIENDS_HEAD_F32=0 keeps the old way.
        self.head_rows_f32 = None
        if head_f32 and head.dtype != torch.float32 and os.environ.get("NODATACENTERSJUSTFRIENDS_HEAD_F32", "1") != "0":
            from .qwen3 import GPU_LOCK as _GL
            with _GL:
                self.head_rows_f32 = head.float()
            if not draft_layers:
                self.head_matrix = None
                self.head = self.head_rows_f32
        self.draft = None
        if draft_layers:
            self.draft = DraftModel(model_dir, self.cfg, draft_layers, self.device,
                                    torch.float32, embed, norm, head)
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.eos_ids = set(self.tokenizer.all_special_ids)

    # -- helpers ------------------------------------------------------------
    def chat_ids(self, prompt: str, system: str | None = None,
                 thinking: bool = False) -> list[int]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        from .qwen3 import GPU_LOCK

        with GPU_LOCK:
            # back on the CPU before the lock is released: argmax/softmax on an
            # MPS tensor from another thread crashed Metal (11-18, 4 chats at once)
            return self._logits(hidden).cpu()

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        # Hidden states come back from the pipeline on the CPU; the LM head may
        # live on the GPU, which is where this 1024x151936 matmul should run.
        x = hidden.to(self.device).float()
        normed = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.eps)) * self.norm.float()
        normed = normed.float()
        if self.head_rows_f32 is not None:
            return torch.nn.functional.linear(normed, self.head_rows_f32)
        head = self.head_matrix
        if head.dtype == torch.float32:
            return normed @ head
        # float32 logits from the bfloat16 head [vocab, hidden], a block of
        # vocab rows at a time (each widened exactly), so answers match a
        # float32 head; F.linear takes the [out, in] layout as it is
        vocab = head.shape[0]
        out = torch.empty(normed.shape[:-1] + (vocab,), dtype=torch.float32, device=normed.device)
        step = 8192
        for begin in range(0, vocab, step):
            out[..., begin:begin + step] = torch.nn.functional.linear(
                normed, head[begin:begin + step].float())
        return out

    # -- generation ---------------------------------------------------------
    def generate(self, prompt: str, max_tokens: int = 32, temperature: float = 0.0,
                 top_p: float = 0.9, seed: int | None = None, system: str | None = None,
                 thinking: bool = False, on_token=None, prefill_chunk: int | None = None,
                 verify_every: int = 0, speculate_k: int = 0) -> GenerationResult:
        ids = self.chat_ids(prompt, system=system, thinking=thinking)
        return self.generate_ids(ids, max_tokens=max_tokens, temperature=temperature,
                                 top_p=top_p, seed=seed, on_token=on_token,
                                 prefill_chunk=prefill_chunk, verify_every=verify_every,
                                 speculate_k=speculate_k)

    def generate_ids(self, ids: list[int], max_tokens: int = 32, temperature: float = 0.0,
                     top_p: float = 0.9, seed: int | None = None,
                     on_token=None, prefill_chunk: int | None = None,
                     on_prefill=None, verify_every: int = 0,
                     speculate_k: int = 0) -> GenerationResult:
        if not ids:
            raise ValueError("prompt must contain at least one token")
        if len(ids) >= 4096:
            raise ValueError("prompt too long")
        if prefill_chunk is not None and prefill_chunk < 1:
            raise ValueError("prefill_chunk must be positive")
        generator = None
        if temperature > 0:
            generator = torch.Generator().manual_seed(
                seed if seed is not None else secrets.randbits(32))
        session = session_id()
        tokens = list(ids)
        trace: list[dict] = []
        recovered: list[str] = []
        self.pipeline.verify_every = max(0, int(verify_every))
        if speculate_k:
            if temperature > 0:
                raise ValueError("speculative decoding supports greedy sampling only")
            if self.draft is None:
                raise ValueError("speculation needs a draft model (draft_layers > 0)")
            # 11-25: this path never freed its sessions (crew + draft): after a few
            # answers the Mac stage refused with "session limit reached"
            return self._generate_speculative(ids, max_tokens, speculate_k, on_token,
                                              prefill_chunk)

        try:
            return self._generate_plain(ids, session, tokens, trace, recovered,
                                        max_tokens, temperature, top_p, generator,
                                        on_token, prefill_chunk, on_prefill)
        finally:
            # Free this prompt's KV cache on every stage, finished or failed.
            # Without this each prompt kept its session and the Mac stage refused
            # the 9th prompt with "session limit reached" (max_sessions=8).
            try:
                self.pipeline.reset(session)
            except Exception:  # noqa: BLE001 - cleanup must never mask the answer
                pass

    def _generate_plain(self, ids, session, tokens, trace, recovered, max_tokens,
                        temperature, top_p, generator, on_token, prefill_chunk,
                        on_prefill) -> GenerationResult:
        prefill_begin = time.perf_counter()
        # Prefill in chunks: bounded memory, and a worker can now be lost at any
        # point in the prompt. The rebuild prefix is always tokens[:offset], so a
        # failure at offset N replays exactly what the workers had executed.
        chunk = prefill_chunk or len(tokens)
        hidden = None
        for offset in range(0, len(tokens), chunk):
            piece = tokens[offset:offset + chunk]
            hidden = self._forward(session, offset, piece, tokens[:offset], recovered)
            if on_prefill is not None:
                on_prefill(offset + len(piece), len(tokens))
        prefill_ms = (time.perf_counter() - prefill_begin) * 1000.0
        position = len(tokens)
        logits = self.logits(hidden[-1])

        decode_begin = time.perf_counter()
        produced = 0
        stream = StreamText(self.tokenizer)
        # batched pipelines merge the next word of every answer decoding at once into
        # one trip per stage; they need to know which answers are decoding (11-25)
        dec = getattr(self.pipeline, "decoding", None)
        if dec is not None:
            dec(True)
        try:
            return self._decode_plain(ids, session, tokens, trace, recovered, max_tokens,
                                      temperature, top_p, generator, on_token, logits,
                                      position, stream, decode_begin, prefill_ms)
        finally:
            if dec is not None:
                dec(False)

    def _decode_plain(self, ids, session, tokens, trace, recovered, max_tokens, temperature,
                      top_p, generator, on_token, logits, position, stream, decode_begin,
                      prefill_ms) -> GenerationResult:
        produced = 0
        while produced < max_tokens:
            token = sample(logits, temperature, top_p, generator)
            produced += 1
            tokens.append(token)
            text = self.tokenizer.decode([token], skip_special_tokens=True)
            trace.append({
                "position": position,
                "token": token,
                "text": text,
                "stage_ms": [round(stage.last_ms, 3) for stage in self.pipeline.stages],
                "layers": [list(stage.layers) for stage in self.pipeline.stages],
                "workers": [stage.spec.name for stage in self.pipeline.stages],
            })
            if on_token is not None:
                on_token(token, stream.push(token))
            if token in self.eos_ids or position + 1 >= 4096:
                break
            if produced >= max_tokens:
                break
            begin = time.perf_counter()
            with GPU_LOCK:
                x = self.embed[token].reshape(1, -1).to(self.dtype)
            fwl = getattr(self.pipeline, "forward_with_logits", None) if getattr(self.pipeline, "batching", False) else None
            logits = None
            if fwl is not None:
                # batched step: the group's output head ran once for every answer in it
                if getattr(self.pipeline, "head_fn", None) is None:
                    self.pipeline.head_fn = self.logits
                try:
                    hidden, logits = fwl(session, position, x)
                except Exception:  # noqa: BLE001 - the normal path below recovers (failover, rebuild)
                    hidden, logits = self._forward(session, position, x, tokens[:-1], recovered), None
            else:
                hidden = self._forward(session, position, x, tokens[:-1], recovered)
            if logits is None:
                logits = self.logits(hidden[-1])
            position += 1
            trace[-1]["roundtrip_ms"] = round((time.perf_counter() - begin) * 1000.0, 3)
        decode_ms = (time.perf_counter() - decode_begin) * 1000.0

        generated = tokens[len(ids):]
        if generated and generated[-1] in self.eos_ids:
            generated = generated[:-1]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return GenerationResult(
            text=text, tokens=tokens, prompt_tokens=len(ids), trace=trace,
            prefill_ms=prefill_ms, decode_ms=decode_ms,
            worker_stats=self.pipeline.stats(), recovered=recovered, session=session,
        )

    # -- speculative decoding ----------------------------------------------
    def _generate_speculative(self, ids: list[int], max_tokens: int, k: int,
                              on_token, prefill_chunk: int | None = None) -> GenerationResult:
        """Greedy speculative decoding: k draft tokens per pipeline round trip.

        The draft model runs locally; the pipeline verifies the whole draft with
        one forward of k+1 rows. Rejected drafts are rolled back with a KV
        truncate on every stage, so distributed state always matches the text.
        """
        session = session_id()
        draft_session = session + "-draft"
        try:
            return self._speculate(ids, max_tokens, k, on_token, session, draft_session)
        finally:
            for reset in (lambda: self.pipeline.reset(session), lambda: self.draft.reset(draft_session)):
                try:
                    reset()
                except Exception:  # noqa: BLE001 - cleanup must never mask the answer
                    pass

    def _speculate(self, ids, max_tokens, k, on_token, session, draft_session) -> GenerationResult:
        tokens = list(ids)
        trace: list[dict] = []
        recovered: list[str] = []
        rounds = drafted = accepted_total = 0

        prefill_begin = time.perf_counter()
        hidden = self._forward(session, 0, tokens, [], recovered)
        self.draft.prefill(draft_session, tokens)
        prefill_ms = (time.perf_counter() - prefill_begin) * 1000.0
        position = len(tokens)
        logits = self.logits(hidden[-1])

        decode_begin = time.perf_counter()
        produced = 0
        stream = StreamText(self.tokenizer)
        while produced < max_tokens:
            token = sample(logits, 0.0, 1.0)
            tokens.append(token)
            produced += 1
            text = self.tokenizer.decode([token], skip_special_tokens=True)
            trace.append({"position": position, "token": token, "text": text,
                          "speculated": 0, "accepted": 0})
            if on_token is not None:
                on_token(token, stream.push(token))
            if token in self.eos_ids or position + 1 >= 4096 or produced >= max_tokens:
                break

            # Draft k tokens locally, starting with the token just emitted. Every
            # draft is fed back so the draft KV stays level with the main KV.
            probe = self.draft.step(draft_session, position, token)
            drafts = []
            for index in range(k):
                candidate = int(torch.argmax(probe).item())
                drafts.append(candidate)
                probe = self.draft.step(draft_session, position + 1 + index, candidate)

            rows = [token] + drafts
            begin = time.perf_counter()
            hidden = self._forward(session, position, rows, tokens[:-1], recovered)
            verify_ms = (time.perf_counter() - begin) * 1000.0
            verdict = self.logits(hidden)
            rounds += 1
            drafted += len(drafts)

            accepted = 0
            for index, candidate in enumerate(drafts):
                if int(torch.argmax(verdict[index]).item()) != candidate:
                    break
                accepted += 1
            accepted_total += accepted
            kept = position + 1 + accepted
            self.pipeline.truncate(session, kept)
            self.draft.truncate(draft_session, kept)

            for index, candidate in enumerate(drafts[:accepted]):
                tokens.append(candidate)
                produced += 1
                text = self.tokenizer.decode([candidate], skip_special_tokens=True)
                trace.append({"position": position + 1 + index, "token": candidate,
                              "text": text, "speculated": len(drafts),
                              "accepted": accepted, "verify_ms": round(verify_ms, 3)})
                if on_token is not None:
                    on_token(candidate, stream.push(candidate))
                if produced >= max_tokens or candidate in self.eos_ids:
                    break
            if produced >= max_tokens or tokens[-1] in self.eos_ids:
                break
            position = kept
            logits = verdict[accepted]
        decode_ms = (time.perf_counter() - decode_begin) * 1000.0

        generated = tokens[len(ids):]
        if generated and generated[-1] in self.eos_ids:
            generated = generated[:-1]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return GenerationResult(
            text=text, tokens=tokens, prompt_tokens=len(ids), trace=trace,
            prefill_ms=prefill_ms, decode_ms=decode_ms,
            worker_stats=self.pipeline.stats(), recovered=recovered, session=session,
            speculation={"rounds": rounds, "drafted": drafted, "accepted": accepted_total,
                          "acceptance_rate": (accepted_total / drafted) if drafted else 0.0,
                          "draft_layers": self.draft.layers},
        )

    def _forward(self, session, start, x, tokens_before, recovered, chunk=64):
        """Pipeline call with standby failover + KV rebuild on worker loss."""
        if isinstance(x, list):
            with GPU_LOCK:
                index = torch.tensor(x, device=self.device)
                hidden = self.embed.index_select(0, index).to(self.dtype)
        else:
            hidden = x
        try:
            return self.pipeline.forward(session, start, hidden)
        except VerificationError as exc:
            # A peer disagreed with its replica: quarantine that peer, promote the
            # replica and replay the prefix so both sides agree on a clean KV.
            replaced = self.pipeline.recover(suspect=exc.stage_name)
            if not replaced:
                raise RuntimeError(
                    f"{exc} and no replica is available to replace the peer") from exc
            recovered.extend(f"quarantined {name}" for name in replaced)
            self._rebuild(session, tokens_before)
            return self.pipeline.forward(session, start, hidden)
        except (RemoteError, ConnectionError, OSError, ValueError) as exc:
            replaced = self.pipeline.recover()
            if not replaced:
                raise RuntimeError(
                    f"worker lost and no standby replica available: {exc}") from exc
            recovered.extend(replaced)
            # KV state on the surviving/replacement peers is gone: rebuild the
            # whole prefix through the new pipeline before retrying this step.
            self._rebuild(session, tokens_before)
            return self.pipeline.forward(session, start, hidden)

    def _rebuild(self, session: str, prefix: list[int], chunk: int = 64) -> None:
        self.pipeline.reset(session)
        for offset in range(0, len(prefix), chunk):
            piece = prefix[offset:offset + chunk]
            with GPU_LOCK:
                index = torch.tensor(piece, device=self.device)
                rows = self.embed.index_select(0, index).to(self.dtype)
            self.pipeline.forward(session, offset, rows)
