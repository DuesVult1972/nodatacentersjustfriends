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

`plan_latency`: one request at a time (minimise the sum of stages).
`plan_throughput`: several chats in flight (minimise the SLOWEST stage, ties by
sum). Written by ChatGPT from our brief 11-18, checked against brute force.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass
class Device:
    name: str
    ms_per_layer: float
    max_layers: int
    round_trip_ms: float = 0.0


class PlanError(ValueError):
    pass


# Decision #180 (Butch 11-25): only devices that hold a real share and keep up carry
# layers. Every device in the chain adds one internet trip per word and its own drop
# risk; an old phone holding ~1% of the model costs more than it gives. Below these
# lines a device never carries layers, even when the pool is short of memory (the host
# waits for a strong device); weak devices seed slices and check math instead.
import os as _os

MIN_SHARE = float(_os.environ.get("NODATACENTERSJUSTFRIENDS_MIN_SHARE", "0.05"))   # of the model's layers
SPEED_FACTOR = float(_os.environ.get("NODATACENTERSJUSTFRIENDS_SPEED_FACTOR", "8"))  # x the fastest device


def min_layers(total_layers: int) -> int:
    """The smallest slice worth a seat: MIN_SHARE of the model, at least 1 layer."""
    return max(1, -(-int(total_layers * MIN_SHARE * 1000) // 1000))


def carries_layers(devices: list[Device], total_layers: int) -> dict[str, str]:
    """name -> "" if the device may carry layers, else why not (Decision #180).
    Speed is compared with the fastest device that holds a real share; the host is
    not compared (it always runs the last layers and the output head)."""
    need = min_layers(total_layers)
    big = [d for d in devices if min(d.max_layers, total_layers) >= need]
    fastest = min((d.ms_per_layer for d in big), default=None)
    out = {}
    for d in devices:
        if min(d.max_layers, total_layers) < need:
            out[d.name] = (f"holds {max(0, d.max_layers)} layer(s), under the {need}-layer "
                           f"minimum ({MIN_SHARE:.0%} of the model)")
        elif fastest and d.ms_per_layer > SPEED_FACTOR * fastest:
            out[d.name] = (f"{d.ms_per_layer:.1f} ms per layer, over {SPEED_FACTOR:g}x the "
                           f"fastest device ({fastest:.1f} ms)")
        else:
            out[d.name] = ""
    return out


def plan_latency(devices: list[Device], total_layers: int, mac_ms_per_layer: float,
                 mac_max_layers: int, mac_min_layers: int = 1, min_slice: int = 1) -> dict:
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
                if 0 < k < min_slice:
                    continue                   # Decision #180: no slices under the minimum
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


# --- throughput objective (ChatGPT, 11-18; tests: tests/test_planner_throughput.py)
def plan_throughput(devices: list[Device], total_layers: int,
                    mac_ms_per_layer: float, mac_max_layers: int,
                    mac_min_layers: int = 1, head_ms: float = 60.0, min_slice: int = 1) -> dict:
    """Minimize maximum pipeline stage time; break ties by minimum total latency.

    Return {layers: {name: int}, mac_layers: int, bottleneck_ms: float,
            ms_per_token: float}.  ms_per_token denotes single-request latency,
    not inverse multi-session throughput. A stage with zero layers has zero cost.
    """
    if total_layers <= 0 or mac_min_layers < 1 or mac_max_layers < mac_min_layers:
        raise PlanError('invalid model size or Mac layer limits')
    if not all(isfinite(x) and x >= 0 for x in (mac_ms_per_layer, head_ms)):
        raise PlanError('invalid Mac timings')
    names = [d.name for d in devices]
    if len(set(names)) != len(names):
        raise PlanError('duplicate device names')
    for d in devices:
        if d.max_layers < 0 or not all(isfinite(x) and x >= 0 for x in (d.ms_per_layer, d.round_trip_ms)):
            raise PlanError('invalid device capacity/timing')
    caps = [min(d.max_layers, total_layers) for d in devices]
    if sum(caps) + mac_max_layers < total_layers:
        raise PlanError('not enough memory in the cluster')
    # Enumerate the finite set of possible bottleneck thresholds, then solve
    # minimum-latency allocation under the smallest feasible threshold.
    # This avoids the incorrect "one lexicographic prefix per layer count" DP:
    # a slightly higher prefix maximum may have much lower sum, and become
    # optimal once a later stage dominates both maxima.
    thresholds = {mac * mac_ms_per_layer + head_ms
                  for mac in range(mac_min_layers, min(mac_max_layers, total_layers) + 1)}
    for d, cap in zip(devices, caps):
        thresholds.update(d.round_trip_ms + k*d.ms_per_layer for k in range(1, cap+1))
    def solve(bound):
        best = {0: (0.0, ())}
        for d, cap in zip(devices, caps):
            nxt = {}
            for used, (latency, picks) in best.items():
                for k in range(min(cap, total_layers-used)+1):
                    if 0 < k < min_slice:
                        continue
                    stage = d.round_trip_ms + k*d.ms_per_layer if k else 0.0
                    if stage > bound + 1e-10:
                        continue
                    key = used+k
                    candidate = (latency+stage, picks+(k,))
                    if key not in nxt or candidate < nxt[key]:
                        nxt[key] = candidate
            best = nxt
        winner = None
        for used, (latency, picks) in best.items():
            mac = total_layers-used
            if not mac_min_layers <= mac <= mac_max_layers:
                continue
            mac_stage = mac*mac_ms_per_layer + head_ms
            if mac_stage > bound + 1e-10:
                continue
            candidate = (latency+mac_stage, picks, mac)
            if winner is None or candidate < winner:
                winner = candidate
        return winner
    sorted_bounds = sorted(thresholds)
    if not sorted_bounds:
        raise PlanError("no placement satisfies memory limits")
    lo, hi = 0, len(sorted_bounds)-1
    while lo < hi:
        mid = (lo+hi)//2
        if solve(sorted_bounds[mid]) is not None:
            hi = mid
        else:
            lo = mid+1
    winner = solve(sorted_bounds[lo])
    if winner is None:
        raise PlanError('no placement satisfies memory limits')
    t, picks, mac = winner
    b = max([mac*mac_ms_per_layer+head_ms] +
            [d.round_trip_ms+k*d.ms_per_layer for d,k in zip(devices,picks) if k])
    return {'layers': dict(zip(names, picks)), 'mac_layers': mac,
            'bottleneck_ms': round(b, 3), 'ms_per_token': round(t, 3)}


# --- Scout's pool (11-21): the small model, for devices too weak to run it alone
SCOUT_MAX_DEVICES = 3          # each extra device adds a network hop to every word
SCOUT_MAX_MS_PER_TOKEN = 250.0  # slower than ~4 words/s and the host Mac's Scout is the better answer


def plan_scout(devices: list[Device], total_layers: int, crew_ok=None,
               max_devices: int = SCOUT_MAX_DEVICES, max_ms: float = SCOUT_MAX_MS_PER_TOKEN):
    """The fewest, fastest devices that hold Scout's whole small model with no
    help from the Mac, or None. `devices` carry Scout-sized ms_per_layer and
    max_layers. crew_ok(names_taken) -> bool: Scout's pool may not leave the crew
    short (Scout has the host Mac as a backup; the crew has nothing).
    Returns {"names": [...], "ranges": [(a, b), ...], "ms_per_token": t} or None."""
    from itertools import combinations

    pool = sorted((d for d in devices if d.max_layers > 0), key=lambda d: d.ms_per_layer)[:8]
    best = None
    for k in range(1, min(max_devices, len(pool)) + 1):      # every small group of the 8 fastest
        for subset in combinations(pool, k):
            if sum(min(d.max_layers, total_layers) for d in subset) < total_layers:
                continue
            try:
                plan = plan_latency(list(subset), total_layers, 0.0, 0, mac_min_layers=0)
            except PlanError:
                continue
            if plan["ms_per_token"] > max_ms:
                continue
            names, ranges, _ = ranges_from_plan(plan, [d.name for d in subset])
            if crew_ok is not None and not crew_ok(set(names)):
                continue
            cand = {"names": names, "ranges": ranges, "ms_per_token": plan["ms_per_token"]}
            # fewer devices win unless more are clearly (10%+) faster
            if best is None or (len(names) <= len(best["names"]) and cand["ms_per_token"] < best["ms_per_token"]) \
                    or cand["ms_per_token"] < best["ms_per_token"] * 0.9:
                best = cand
    return best
