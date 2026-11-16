"""Speed-aware layer placement for one cluster (hub topology).

Every device reports how long it takes to run one layer of this model and how
many layers fit in its memory; the host measures each device's round trip. The
planner then chooses WHICH devices to use and HOW MANY layers each runs so the
time per token is smallest:

    time per token = mac_ms * mac_layers + sum over used devices of
                     (ms_per_layer * layers + round_trip_ms)

A device that would only slow the token down gets 0 layers and stays connected
as a standby. This is the joint device-selection + partition idea from
EdgeShard / PipeEdge / LinguaLinked, solved exactly by dynamic programming
(the problem is tiny: devices x layers).

Latency objective only (one request at a time). A throughput objective
(several requests in flight, minimise the slowest stage) is a later step.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Device:
    name: str
    ms_per_layer: float
    max_layers: int
    round_trip_ms: float = 0.0


class PlanError(ValueError):
    pass


def plan_latency(devices: list[Device], total_layers: int, mac_ms_per_layer: float,
                 mac_max_layers: int, mac_min_layers: int = 1) -> dict:
    """Returns {"layers": {device_name: n}, "mac_layers": n, "ms_per_token": t}.

    Devices keep their given order; the Mac always runs the last layers (it
    holds the output head), at least `mac_min_layers` of them.
    """
    if total_layers <= 0:
        raise PlanError("model has no layers")
    caps = [max(0, min(d.max_layers, total_layers)) for d in devices]
    reachable = sum(caps) + mac_max_layers
    if reachable < total_layers:
        raise PlanError(f"not enough memory in the cluster: the model has {total_layers} "
                        f"layers, the devices can hold {reachable}")
    inf = float("inf")
    # best[l] = (cost, assignment list) using the devices seen so far for l layers
    best: list[tuple[float, list[int]]] = [(0.0, [])] + [(inf, [])] * total_layers
    for device, cap in zip(devices, caps):
        nxt = [(inf, [])] * (total_layers + 1)
        for used, (cost, picks) in enumerate(best):
            if cost == inf:
                continue
            for k in range(0, min(cap, total_layers - used) + 1):
                extra = 0.0 if k == 0 else device.round_trip_ms + k * device.ms_per_layer
                if cost + extra < nxt[used + k][0]:
                    nxt[used + k] = (cost + extra, picks + [k])
        best = nxt
    winner = None
    for used, (cost, picks) in enumerate(best):
        mac = total_layers - used
        if cost == inf or not (mac_min_layers <= mac <= mac_max_layers):
            continue
        total = cost + mac * mac_ms_per_layer
        if winner is None or total < winner[0]:
            winner = (total, picks, mac)
    if winner is None:
        raise PlanError("no placement satisfies the memory limits")
    total, picks, mac = winner
    return {"layers": {d.name: k for d, k in zip(devices, picks)},
            "mac_layers": mac, "ms_per_token": round(total, 1)}


def ranges_from_plan(plan: dict, order: list[str]) -> tuple[list[str], list[tuple[int, int]], int]:
    """Contiguous layer ranges for the devices that got layers, in `order`;
    returns (names, ranges, first_mac_layer)."""
    names, ranges, start = [], [], 0
    for name in order:
        n = plan["layers"].get(name, 0)
        if n > 0:
            names.append(name)
            ranges.append((start, start + n))
            start += n
    return names, ranges, start
