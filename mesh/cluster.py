"""Cluster configuration: a JSON file instead of hand-written plans.

    {
      "model_id": "qwen3-0.6b",
      "model_path": "models/Qwen3-0.6B",
      "coordinator_device": "mps",
      "dtype": "float32",
      "nodes": [
        {"name": "mac", "local": true, "device": "mps", "weight": 2.0, "memory_gb": 12},
        {"name": "alex-pc", "host": "100.64.0.5", "port": 9101, "token": "...",
         "weight": 3.0, "memory_gb": 20, "latency_ms": 25},
        {"name": "sam-mac", "host": "sam.example.net", "port": 9101, "token": "...",
         "layers": [24, 28], "weight": 1.0}
      ]
    }

Layers are assigned by `weight` when omitted, and validated against the model's
layer count and each peer's declared memory.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .coordinator import NodeSpec, PlanError, plan_layers
from .qwen3 import Qwen3Config, load_config

ITEMSIZE = {"float32": 4, "bfloat16": 2, "float16": 2}


@dataclass
class Cluster:
    model_id: str
    model_path: str
    dtype: str
    coordinator_device: str
    nodes: list[NodeSpec] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def local(self) -> NodeSpec:
        local = [n for n in self.nodes if n.local]
        if not local:
            raise PlanError("cluster has no local node; the coordinator must also work")
        return local[0]

    def describe(self) -> list[dict]:
        return [{"name": n.name, "host": n.host, "port": n.port, "local": n.local,
                 "layers": list(n.layers) if n.layers else None,
                 "device": n.device, "latency_ms": n.latency_ms} for n in self.nodes]


def load_cluster(path: str | Path) -> tuple[Cluster, Qwen3Config]:
    raw = json.loads(Path(path).read_text())
    model_path = raw.get("model_path")
    if not model_path:
        raise PlanError("cluster file needs model_path")
    cfg, _ = load_config(model_path)
    dtype = str(raw.get("dtype", "float32"))
    if dtype not in ITEMSIZE:
        raise PlanError(f"unsupported dtype {dtype!r}")

    nodes: list[NodeSpec] = []
    for entry in raw.get("nodes", []):
        spec = NodeSpec.from_dict({**entry, "model_id": raw.get("model_id", "default")})
        if spec.layers is None and not spec.local:
            if not spec.host or not spec.port:
                raise PlanError(f"node {spec.name} needs host and port")
            if len(spec.token) < 16:
                raise PlanError(f"node {spec.name} needs a token of at least 16 characters")
        nodes.append(spec)
    if not nodes:
        raise PlanError("cluster file has no nodes")

    explicit = [n for n in nodes if n.layers is not None]
    implicit = [n for n in nodes if n.layers is None]
    if explicit and implicit:
        # Fill the gaps left by explicit ranges using the implicit nodes' weights.
        ranges = _fill_gaps(cfg, explicit, implicit)
        for node, layers in zip(sorted(implicit, key=lambda n: n.name), ranges):
            node.layers = layers
    elif implicit:
        weights = [float(_weight(n)) for n in implicit]
        for node, layers in zip(implicit, plan_layers(cfg, weights)):
            node.layers = layers

    _validate(cfg, nodes, dtype)
    cluster = Cluster(model_id=str(raw.get("model_id", "default")),
                      model_path=str(model_path),
                      dtype=dtype,
                      coordinator_device=str(raw.get("coordinator_device", "cpu")),
                      nodes=nodes)
    return cluster, cfg


def _weight(node: NodeSpec) -> float:
    return getattr(node, "weight", 1.0)


def _fill_gaps(cfg: Qwen3Config, explicit: list[NodeSpec],
               implicit: list[NodeSpec]) -> list[tuple[int, int]]:
    """Give the implicit nodes the layers left free by the explicit ranges."""
    covered = sorted(n.layers for n in explicit)
    free: list[int] = []
    cursor = 0
    for start, end in covered:
        free.extend(range(cursor, start))
        cursor = max(cursor, end)
    free.extend(range(cursor, cfg.layers))
    if not free:
        raise PlanError("explicit layer ranges already cover the model")
    if len(free) < len(implicit):
        raise PlanError(f"{len(implicit)} nodes but only {len(free)} free layers")

    weights = [_weight(n) for n in implicit]
    total = sum(weights) or float(len(implicit))
    counts, used, acc = [], 0, 0.0
    for index, weight in enumerate(weights):
        if index == len(weights) - 1:
            count = len(free) - used
        else:
            acc += weight
            count = max(1, int(round(len(free) * acc / total)) - used)
        counts.append(count)
        used += count
    if used > len(free):
        raise PlanError("weights do not fit the free layers")

    ranges, offset = [], 0
    for count in counts:
        chunk = free[offset:offset + count]
        ranges.append((chunk[0], chunk[-1] + 1))
        offset += count
    return ranges


def _validate(cfg: Qwen3Config, nodes: list[NodeSpec], dtype: str) -> None:
    ordered = sorted(nodes, key=lambda n: n.layers[0])
    cursor = 0
    for node in ordered:
        start, end = node.layers
        if start != cursor:
            raise PlanError(f"layer gap or overlap at {start} (expected {cursor}) for {node.name}")
        if end > cfg.layers:
            raise PlanError(f"{node.name} range {start}:{end} exceeds {cfg.layers} layers")
        need = cfg.bytes_per_layer(ITEMSIZE[dtype]) * (end - start)
        budget = getattr(node, "memory_gb", 0) * 1e9 * 0.8
        if budget and need > budget:
            raise PlanError(
                f"{node.name} needs {need/1e9:.1f} GB for layers {start}:{end} "
                f"but declared {budget/1e9:.1f} GB usable")
        cursor = end
    if cursor != cfg.layers:
        raise PlanError(f"plan covers {cursor} of {cfg.layers} layers")
