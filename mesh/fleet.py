"""Hands-off device fleet for the host (`--plan auto`).

Every browser that connects becomes a Peer and stays one until it disconnects.
The Fleet measures peers, plans layer placement, loads them, and keeps the
pipeline whole without restarts or an exact device count:

* `--workers N` is a minimum. More devices may join at any time; the ones the
  plan does not need wait as standbys.
* A device that drops keeps its seat for `grace` seconds. If it comes back (the
  page reconnects by itself) it gets the same layers again (saved on the device,
  so no download). Otherwise a standby that can hold those layers takes the seat,
  and if none can, the fleet re-plans with whoever is connected.
* A device that reconnects while the host is loading is simply loaded again; the
  host never waits on a dead connection.
* If the connected devices cannot hold the model, the fleet says how far short
  it is and waits for more devices instead of exiting.
* Memory limits are learned per device: a page that gets killed while loading
  leaves a marker, reports it when it reopens, and that device is given fewer
  layers from then on (`DeviceLimits`). A plain network drop or a sleeping
  screen does not count as a crash.
"""
from __future__ import annotations

import json
import os
import re

CREW_CTX = min(2048, int(os.environ.get("NODATACENTERSJUSTFRIENDS_CREW_CTX", "2048")))   # 2048 = the device attention kernel's limit (webbk ATTN_MAX_CTX)
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def log(event: str, **fields) -> None:
    # one write per line: print() writes the text and the newline separately,
    # so lines from two threads could end up glued together
    import sys

    sys.stdout.write(json.dumps({"event": event, **fields}) + "\n")
    sys.stdout.flush()


class PlanWaiting(Exception):
    """The connected devices cannot hold the model yet."""


class LoadFailed(Exception):
    def __init__(self, names):
        super().__init__(", ".join(names))
        self.names = names


# --------------------------------------------------------------------------
# Learned per-device memory limits

RETEST_S = float(os.environ.get("NODATACENTERSJUSTFRIENDS_RETEST_S", "1800"))  # first GPU re-test; doubles each time
CRASH_TTL = 24 * 3600   # a crash lowers the limit for a day, then it is retried
LOAD_SETTLE_S = 60.0    # a device that dies this soon after loading failed that load
CHECK_EVERY_S = float(os.environ.get("NODATACENTERSJUSTFRIENDS_CHECK_EVERY_S", "900"))  # repeat math check while idle
BAD_MATH_TTL = 24 * 3600   # a device that failed the math check carries no layers for a day
MASS_DROP_S = 10.0
STEP_UP_MAX_MB = 6144      # the most a step-up test asks for (keep in step with mesh/webbk.py)
STEADY_S, DROP_MEMORY_S = 600, 7200   # a device that dropped: 10 min steady before layers (drops remembered 2 h)
MEASURE_KEEP_S = float(os.environ.get("NODATACENTERSJUSTFRIENDS_MEASURE_KEEP_S", str(12 * 3600)))   # a device's last test stays good this long
# 11-26 live: the RTX scored 0.9987 / 1.0 / 0.9989 / 0.983 / 0.993 on the same 47 layers;
# one input that flips an expert choice moved it under 0.99 and benched the whole crew for
# a day. A broken device lands far off (cosine well under 0.9). Near the line = check again
# with another input; banned only when far off or near the line NEAR_STRIKES times in a row.
NEAR_COS = 0.95
NEAR_REL = 0.35
NEAR_STRIKES = 3
NEAR_RECHECK_S = 60
RECOVER_MAX_S = float(os.environ.get("NODATACENTERSJUSTFRIENDS_RECOVER_MAX_S", "900"))  # an answer waits at most this long


class DeviceLimits:
    """Per device id and model: the most layers that loaded fine, and the fewest
    at which the page was killed. Stored as JSON so it survives host restarts."""

    def __init__(self, path: str | Path | None = None):
        default = Path.home() / ".nodatacentersjustfriends" / "device_limits.json"
        self.path = Path(path or os.environ.get("NODATACENTERSJUSTFRIENDS_LIMITS") or default)
        self._lock = threading.Lock()
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True))
        except OSError:
            pass

    def _entry(self, dev: str, model: str) -> dict:
        return self.data.setdefault(dev, {}).setdefault(model, {})

    @staticmethod
    def _rule(entry: dict) -> int | None:
        """Layers allowed by a recent crash in `entry`, or None if no crash.
        Never again at or above the crash; no probing back up: on a phone every
        failed probe is a killed tab, and after two in a row Safari shows its own
        error page, which only a person can reload. A crash expires after a day
        and the full budget is tried again."""
        crash = entry.get("crash_layers")
        if not crash or time.time() - entry.get("crash_t", 0) >= CRASH_TTL:
            return None
        # one layer below the crash when it is small (phones: 3 crashed, 2 is
        # right; halving to 1 wasted half the phone), half when it is large.
        # A precise report (2026-11-21: layer-by-layer loading says exactly
        # which layer failed) is always one below.
        step = crash - 1 if (crash <= 4 or entry.get("precise")) else crash // 2
        return max(entry.get("ok_layers", 0), step)

    def cap(self, dev: str, model: str, layers: int, kind: str | None = None,
            use_kind: bool = True) -> int:
        """`layers` (what the device's budget allows) lowered by a recent crash of
        this device, or else of another device of the same kind (three identical
        iPhones should not each have to crash to learn the same limit)."""
        if not dev:
            return layers
        if self.math_banned(dev, model):
            return 0                               # failed the math check: no layers for a day
        with self._lock:
            own = dict(self.data.get(dev, {}).get(model, {}))
            # 11-26: siblings only of the SAME model of device ("desktop|mac|Mac · Apple M3"),
            # never a generic bucket: "desktop" lumped a 20 GB RTX PC with an 8 GB M3 and
            # offered every desktop the 28 layers one of them once loaded
            # (a sibling's CRASH may still lower a generic group: that direction is safe)
            precise = self.data.get(dev, {}).get("_kind")
            kind = kind or precise
            same = dict(self.data.get(f"kind:{kind}", {}).get(model, {})) if kind else {}
            exact = precise if precise and "|" in precise else (kind if kind and "|" in kind else None)
            same_ok = dict(self.data.get(f"kind:{exact}", {}).get(model, {})) if exact else {}
        mine = self._rule(own)
        if mine is not None:
            # a precise report proved everything below the crash, even past the
            # starting budget (11-21: a climbing device must not fall back to it)
            if own.get("precise"):
                return max(0, mine)
            return max(0, min(max(layers, own.get("ok_layers", 0)), mine))
        # Climb, carefully (Butch 11-21: no fixed ceiling; newer iPhones and M-chip
        # iPads are the pool's best assets). Start from the most this device, or
        # another device of the SAME model, has proven. A device that has loaded
        # that much cleanly twice is offered a bit more: one layer, or 1/8 more on
        # big slices. A crash at the new size sends it back to one below the layer
        # that killed it (rule above), for a day; then it climbs again.
        ok = own.get("ok_layers", 0)
        sibling_ok = same_ok.get("ok_layers", 0) if use_kind else 0
        best = max(ok, sibling_ok)
        if best >= layers and ok >= best and own.get("clean", 0) >= 2:
            return best + max(1, best // 8)
        layers = max(layers, best)     # never offer less than it (or its model) has proven
        crash = same.get("crash_layers")
        if use_kind and crash and time.time() - same.get("crash_t", 0) < CRASH_TTL:
            # a sibling died at `crash` layers: stay just below that (not at what
            # some sibling happened to be given, which says nothing about limits)
            return max(0, min(layers, max(own.get("ok_layers", 0), crash - 1)))
        return layers

    def bad_math(self, dev: str, model: str) -> None:
        if not dev:
            return
        with self._lock:
            self._entry(dev, model)["bad_math_t"] = time.time()
            self._save()

    # 11-26 (Butch: "i cant reload them. you have to, or they cant be"): a host restart
    # forgot every measurement, so every device had to pass the test again - and a tab
    # in the background can't (the test waits for the screen). Kept per device + model.
    def remember(self, dev: str, model: str, measured: dict) -> None:
        if not dev or not measured or measured.get("kind") == "no-gpu" or measured.get("fell_back"):
            return
        with self._lock:
            self._entry(dev, model)["measured"] = {**measured, "t": time.time()}
            self._save()

    def recall(self, dev: str, model: str, max_age_s: float = MEASURE_KEEP_S) -> dict | None:
        with self._lock:
            m = self.data.get(dev, {}).get(model, {}).get("measured")
        if not dev or not m or time.time() - m.get("t", 0) > max_age_s:
            return None
        out = {k: v for k, v in m.items() if k != "t"}
        # a person confirmed this device since it was tested: use their name for it
        ident = out.get("ident") or {}
        if ident.get("key"):
            from .devices import _confirmed
            named = _confirmed().get(ident["key"])
            if named and named != ident.get("label"):
                out["ident"] = {**ident, "label": named, "how": "a person confirmed this signature"}
        return out

    def math_banned(self, dev: str, model: str) -> bool:
        with self._lock:
            t = self.data.get(dev, {}).get(model, {}).get("bad_math_t", 0)
        return bool(dev) and time.time() - t < BAD_MATH_TTL

    def set_kind(self, dev: str, kind: str | None) -> None:
        if dev and kind and self.data.get(dev, {}).get("_kind") != kind:
            with self._lock:
                self.data.setdefault(dev, {})["_kind"] = kind
                self._save()

    def loaded(self, dev: str, model: str, layers: int) -> None:
        if not dev or layers <= 0:
            return
        with self._lock:
            kind = self.data.get(dev, {}).get("_kind")
            for key in ([dev] + ([f"kind:{kind}"] if kind else [])):
                entry = self._entry(key, model)
                prev = entry.get("ok_layers", 0)
                if key == dev:      # clean loads at its best size so far
                    entry["clean"] = entry.get("clean", 0) + 1 if layers == prev else (
                        1 if layers > prev else entry.get("clean", 0))
                entry["ok_layers"] = max(prev, layers)
                entry["best"] = max(entry.get("best", 0), layers)
                if key == dev and layers >= 0.9 * entry["best"]:
                    entry.pop("strikes", None)        # a clean load near its best clears strikes
                entry.get("fails", {}).pop(str(layers), None)
                if entry.get("crash_layers", 10 ** 9) <= layers:
                    entry.pop("crash_layers", None)     # it just loaded that many
                    entry.pop("crash_t", None)
            self._save()

    def load_failed(self, dev: str, model: str, layers: int) -> bool:
        """A load of `layers` failed without a crash report (the connection
        dropped). Once is bad luck (Wi-Fi); the same size failing twice is a
        limit: treat it as a crash. Returns True when it was."""
        if not dev or layers <= 0:
            return False
        with self._lock:
            fails = self._entry(dev, model).setdefault("fails", {})
            fails[str(layers)] = fails.get(str(layers), 0) + 1
            count = fails[str(layers)]
            self._save()
        if count >= 2:
            self.crashed(dev, model, layers)
            return True
        return False

    def died_after_load(self, dev: str, model: str, layers: int) -> bool:
        """The page died within LOAD_SETTLE_S of finishing a load of `layers`. Counted apart
        from `fails` (a successful load clears those, and this device loads fine every time
        before it dies). Twice within a day = a crash at that size. Returns True then."""
        if not dev or layers <= 0:
            return False
        now = time.time()
        with self._lock:
            settle = self._entry(dev, model).setdefault("settle_fails", {})
            count, t = settle.get(str(layers), [0, 0])
            count = 1 if now - t >= CRASH_TTL else count + 1
            settle[str(layers)] = [count, now]
            self._save()
        if count >= 2:
            self.crashed(dev, model, layers)
            return True
        return False

    def crashed(self, dev: str, model: str, layers: int, precise: bool = False) -> None:
        """`layers` failed (the page was killed or stopped while holding that many).
        precise: the device said exactly which layer, so layers - 1 is proven.

        11-24 (Butch: "it comes up often"): a failure at or below the most this device has ever held
        (`best`) cannot be its memory limit by itself: reloads, closed tabs, stalls and Wi-Fi look
        the same. First strike: noted, no cut. Second within a day: down to 90% of best at most.
        Third: the strict rule. Failures above best (climbing) still teach at once. `best` is never
        overwritten by a failure."""
        if not dev or layers <= 0:
            return
        now = time.time()
        with self._lock:
            kind = self.data.get(dev, {}).get("_kind")
            own = self._entry(dev, model)
            best = max(own.get("best", 0), own.get("ok_layers", 0))
            own["best"] = best
            strikes = 0
            # big devices only: on a phone every failed try is a killed tab (Safari shows its own
            # error page after two), so small devices keep the strict, immediate rule
            if best >= 8 and layers <= best:
                if now - own.get("strike_t", 0) >= CRASH_TTL:
                    own["strikes"] = 0
                strikes = own["strikes"] = own.get("strikes", 0) + 1
                own["strike_t"] = now
                if strikes == 1:
                    self._save()
                    return                         # noted only
            for key in ([dev] + ([f"kind:{kind}"] if kind else [])):
                entry = self._entry(key, model)
                if strikes == 2:
                    floor = max(1, int(best * 0.9))
                    cut = max(layers, floor + 1)  # _rule allows one below the crash
                    entry["crash_layers"] = min(entry.get("crash_layers", 10 ** 9), cut) \
                        if entry.get("crash_layers", 0) > floor else cut
                    entry.pop("precise", None)
                    entry["crash_t"] = now
                    if key == dev:
                        entry["ok_layers"] = max(floor, min(entry.get("ok_layers", best), cut - 1))
                    continue
                entry["crash_layers"] = min(entry.get("crash_layers", 10 ** 9), layers)
                entry["crash_t"] = now
                if precise:
                    entry["precise"] = True
                if entry.get("ok_layers", 0) >= layers:  # it was fine before, not now
                    entry["ok_layers"] = layers - 1
            self._save()


# --------------------------------------------------------------------------
# Device names from what a web page may see. Safari never tells a page its exact
# model, but screen size (points, portrait) and pixel density narrow it to a
# family of models that share a screen.

GENERIC = {"iphone": "iPhone", "ipad": "iPad", "mac": "Mac", "android": "Android phone",
           "pc": "PC", "device": "device"}


def model_name(base: str, screen: str, ua: str = "") -> str:
    """A device's name before it is measured. A name the page was given (typed on
    the device, or ?name=kitchen-ipad) is kept. An iPhone/iPad whose screen
    matches exactly one model in Apple's specs is called that (mesh/devices.py);
    anything else gets its plain type ("iPhone", "Android phone"), never a guess."""
    if base not in GENERIC:
        return base
    from .devices import identify

    try:
        w, rest = screen.split("x", 1)
        h, dpr = rest.split("@", 1)
        sig = {"ua": ua or ("iPhone" if base == "iphone" else ""), "w": float(w), "h": float(h),
               "dpr": float(dpr), "touch": 5 if base == "ipad" else 0}
        if base == "ipad" and "iPad" not in sig["ua"] and "Macintosh" not in sig["ua"]:
            sig["ua"] = "iPad"
        ident = identify(sig)
        if base in ("iphone", "ipad") and ident["confidence"] == "exact":
            return ident["label"]
    except (ValueError, KeyError):
        pass
    return GENERIC[base]


# --------------------------------------------------------------------------
# One connected browser


def _peer_class():
    from .host import WSStage

    class Peer(WSStage):
        def __init__(self, name, conn, dev, have, ua):
            super().__init__(name, conn, (0, 0))
            self.dev = dev
            self.have = set(have)
            self.ua = ua
            self.loaded = None          # (model, start, end) held in its memory
            self.loaded_scout = None    # same, for its Scout engine (Scout's pool)
            self.last_seen = time.time()
            self.gone = threading.Event()
            self.kind = None
            self.ident = None          # mesh/devices.py identity from the probe
            self.joined = time.time()

        # 11-25: a few rows this device really received, for unpredictable math checks
        def _remember(self, x, pool):
            if pool is None and getattr(x, "ndim", 0) == 2 and x.shape[0]:
                recent = self.__dict__.setdefault("recent_rows", [])
                recent.append(x[-1].detach().to("cpu").float().clone())
                del recent[:-8]

        def forward(self, session, start, x, pool=None):
            self._remember(x, pool)
            return super().forward(session, start, x, pool=pool)

        def submit(self, session, start, x, pool=None):
            self._remember(x, pool)
            return super().submit(session, start, x, pool=pool)

        def _lost(self, why: str) -> None:
            if not getattr(self, "lost_why", None):
                self.lost_why = why
            super()._lost(why)
            self.gone.set()

        @property
        def alive(self) -> bool:
            return not self._closed and not self.gone.is_set()

        def stats(self) -> dict:
            return dict(super().stats(), dev=self.dev, kind=self.kind)

    return Peer


# --------------------------------------------------------------------------


class FleetPipelineMixin:
    """HostPipeline whose browser stages can be swapped while it runs."""

    fleet = None

    def recover(self, suspect=None, wait: float | None = None) -> list[str]:
        """Wait for dropped seats to fill again. 11-25 gap 4 (DEVICE_RULES rule 8): the
        base wait is grace + load idle, but it keeps going as long as the fleet is
        visibly fixing it (a replacement loading with progress, or a re-plan under way),
        up to RECOVER_MAX_S, so a slow replacement or a re-plan doesn't fail the answer."""
        fleet = self.fleet
        dropped = [i for i, peer in enumerate(fleet.seats) if peer is None or not peer.alive]
        if not dropped:
            return []
        names = [fleet.seat_names[i] for i in dropped]
        log("recovery_waiting", workers=names)
        begin = time.time()
        base = begin + (wait if wait is not None else fleet.grace + fleet.load_idle)
        seats_then = fleet.seats
        with fleet.cond:
            while True:
                now = time.time()
                if fleet.seats is not seats_then:          # a re-plan published a new chain
                    if all(p is not None and p.alive for p in fleet.seats):
                        log("recovered", workers=names, how="re-plan", seconds=round(now - begin, 1))
                        return names
                elif all(fleet.seats[i] is not None and fleet.seats[i].alive for i in dropped):
                    log("recovered", workers=names, seconds=round(now - begin, 1))
                    return names
                working = fleet.building or any(
                    now - getattr(fleet.filling_peer.get(i), "last_seen", 0) < fleet.load_idle
                    for i in dropped if i in fleet.filling)
                if now >= base and not (working and now - begin < RECOVER_MAX_S):
                    break
                if working and now >= base:
                    fleet.status = "a device dropped; the crew is reloading its part"
                fleet.cond.wait(0.25)
        log("recovery_timeout", workers=names, seconds=round(time.time() - begin, 1))
        return []

    def check_alive(self, timeout: float = 5.0) -> None:
        """Before a prompt: every seat answers, or the prompt waits for its seat to
        fill (rule 8 of docs/DEVICE_RULES.md). 11-25 gap 1: a device that dropped
        between the seat check and its stats call ("X is reconnecting") failed the
        answer instead of waiting."""
        for attempt in range(3):
            if any(peer is None or not peer.alive for peer in self.fleet.seats):
                self.recover()
            try:
                return super().check_alive(timeout)
            except (ConnectionError, OSError, RuntimeError, TimeoutError) as exc:
                if attempt == 2:
                    if self.fleet.status.startswith("waiting for more devices"):
                        # say what is wrong, not which device is "reconnecting"
                        raise RuntimeError("the crew is short of devices right now: "
                                           + self.fleet.status.split(": ", 1)[-1]) from exc
                    raise
                log("check_alive_retry", error=str(exc)[:160],
                    note="a device dropped just before the answer: waiting for its seat")
                with self.fleet.cond:
                    self.fleet.cond.wait(0.5)    # let the drop reach the seat list


class ScoutStage:
    """A device's place in Scout's pool: the same connection as its crew seat,
    every frame tagged pool='scout' so the device uses its Scout engine (which may
    be its own Scout, already loaded) instead of its crew slice."""

    def __init__(self, peer, layers):
        self.peer = peer
        self.layers = tuple(layers)

    def __getattr__(self, name):
        return getattr(self.peer, name)

    @property
    def alive(self):
        return self.peer.alive

    def forward(self, session, start, x):
        return self.peer.forward(session, start, x, pool="scout")

    def submit(self, session, start, x):
        return self.peer.submit(session, start, x, pool="scout")

    def reset(self, session):
        return self.peer.reset(session, pool="scout")

    def truncate(self, session, keep):
        return self.peer.truncate(session, keep, pool="scout")

    def fork(self, src, dst, keep):
        return self.peer.fork(src, dst, keep, pool="scout")


class ScoutPipelineMixin:
    """Scout's pool: no waiting for a dropped device (the host Mac's Scout
    answers instead); the fleet re-plans in the background."""

    fleet = None

    def check_alive(self, timeout: float = 5.0) -> None:
        if any(p is None or not p.alive for p in self.stages):
            raise RuntimeError("a Scout pool device dropped")
        super().check_alive(timeout)

    def recover(self, suspect=None, wait: float | None = None) -> list[str]:
        return []


class Fleet:
    def __init__(self, state, model_path: str, cfg, token: str, *, min_workers: int = 1,
                 mac_max_layers: int = 0, desktop_budget_mb: int = 0,
                 budgets: dict | None = None, grace: float = 30.0, settle: float = 3.0,
                 load_idle: float = 45.0, limits: DeviceLimits | None = None,
                 bits: int = 8, objective: str = "auto", light_path: str | None = None):
        self.state = state
        self.objective = objective      # "auto" = latency, "throughput" = slowest stage
        self.model_path = model_path
        self.model_id = Path(model_path).name
        self.cfg = cfg
        self.token = token
        self.min_workers = max(1, min_workers)
        self.mac_max_layers = mac_max_layers
        self.desktop_budget_mb = desktop_budget_mb
        self.budgets = budgets or {}
        self.grace = grace
        self.settle = settle
        self.load_idle = load_idle
        self.limits = limits or DeviceLimits()
        self.Peer = _peer_class()
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.peers: dict[str, object] = {}      # name -> live Peer
        self.measured: dict[str, dict] = {}     # device id (or name) -> probe result
        self._probing: set[str] = set()          # devices whose check is running now
        self.seats: list = []                   # Peer or None, in pipeline order
        self.seat_names: list[str] = []
        self.seat_devs: list[str] = []
        self.ranges: list[tuple[int, int]] = []
        self.vacant_since: dict[int, float] = {}
        self.filling: set[int] = set()
        self.filling_peer: dict[int, object] = {}  # seat index -> the replacement loading it
        self.building = False                      # a full measure/plan/load is under way
        self.local = None
        self.local_start = None
        self.pipeline = None
        self.coordinator = None
        self.last_change = time.time()
        self.status = "waiting for devices"
        self._mac_cache = None                   # (ms_per_layer, cap, dtype)
        from .host import _layer_params

        self.bits = bits
        # bytes of one layer's slice: int8 = 1 byte/weight + a scale per row;
        # Q4 = half a byte + a 4-byte scale per 64 weights
        per_weight = 1.0 if bits == 8 else 0.5 + 4 / 64
        self.layer_bytes = int(_layer_params(cfg) * per_weight) + 4 * (
            cfg.heads * cfg.head_dim * 2 + cfg.hidden * 2
            + cfg.kv_heads * cfg.head_dim * 2 + cfg.intermediate * 2)
        # learned limits are per model AND slice format
        self.model_id = self.model_id + (".q4" if bits == 4 else "")
        # Scout's pool (11-21): devices too weak to run Scout alone use a small
        # chain of devices carrying Scout's model (always 4-bit), planned first
        # but never at the crew's expense; the host Mac's Scout is the backup.
        self.light = None
        if light_path:
            from .qwen3 import load_config

            lcfg, _ = load_config(light_path)
            self.light = {"path": light_path, "cfg": lcfg, "model_id": Path(light_path).name + ".q4",
                          "layer_bytes": int(_layer_params(lcfg) * (0.5 + 4 / 64)) + 4 * (
                              lcfg.heads * lcfg.head_dim * 2 + lcfg.hidden * 2
                              + lcfg.kv_heads * lcfg.head_dim * 2 + lcfg.intermediate * 2)}
        self._no_layers: dict[str, str] = {}     # device name -> why it carries no layers (#180)
        self.scout_seats: list = []
        self.scout_names: list[str] = []
        self.scout_ranges: list[tuple[int, int]] = []
        self.scout_pipeline = None
        self.scout_coordinator = None

    # -- connections ----------------------------------------------------------

    def join(self, sock, query: dict) -> None:
        """Called on the connection's own thread; returns when the peer is gone."""
        from .protocol import Connection

        first = lambda key, default="": (query.get(key) or [default])[0]
        base = model_name(first("name", "device")[:32] or "device", first("screen")[:24],
                          first("ua"))
        dev = first("dev")[:32]
        have = [h for h in first("have").split(",") if h]
        crashed = first("crashed")[:80]
        if crashed:
            self._note_crash(dev, crashed)
        code = first("code")[:40]
        from .host import code_version
        if code and code != code_version():
            # 11-26 (mixed versions): a page on other code (an old tab, or a host that just
            # switched) never joins; it reloads and comes back on this host's code
            log("worker_old_code", name=base, dev=dev, page=code, host=code_version())
            try:
                from .protocol import send_frame
                send_frame(sock, {"op": "reload", "why": "the host runs other code"})
            except Exception:  # noqa: BLE001 - it reloads by itself when the socket closes anyway
                pass
            return
        with self.cond:
            name = None
            for old_name, old in list(self.peers.items()):
                if dev and old.dev == dev:
                    name = old_name          # same device: keep its name
                    old._lost("the device reconnected")
            if name is None:
                # a device that was in a seat before keeps that seat's name
                for i, seat_dev in enumerate(self.seat_devs):
                    if dev and seat_dev == dev:
                        name = self.seat_names[i]
            if name is None:
                name, n = base, 2
                taken = set(self.peers) | set(self.seat_names)
                while name in taken:
                    name, n = f"{base} #{n}", n + 1
            peer = self.Peer(name, Connection(sock, f"ws:{name}"), dev, have,
                             first("ua")[:60])
            peer.code = code
            peer.backend = first("backend")[:10]      # the engine this page load picked
            peer.on_lost = self._on_lost
            peer.on_signal = self._relay           # WebRTC offers/answers (seeding)
            self.peers[name] = peer
            self.last_change = time.time()
            self.cond.notify_all()
        log("worker_connected", name=name, dev=dev, crashed=crashed or None)
        peer.gone.wait()

    def _note_crash(self, dev: str, slice_id: str) -> None:
        try:
            model, span = slice_id.rsplit(":", 1)
            span, _, at = span.partition("@")       # "@layer": which layer was loading
            start, end = (int(v) for v in span.split("-"))
            at = int(at) if at else None
        except ValueError:
            return
        if model not in (self.model_id, (self.light or {}).get("model_id")) or end <= start:
            return
        if at is not None and start <= at < end:
            self.limits.crashed(dev, model, at - start + 1, precise=True)
            log("device_crashed_loading", dev=dev, layers=at - start + 1, held=at - start,
                note=f"killed while loading layer {at}: this device holds {at - start} from now on")
            return
        self.limits.crashed(dev, model, end - start)
        log("device_crashed_loading", dev=dev, layers=end - start,
            note="this device gets fewer layers from now on")

    def _on_lost(self, peer) -> None:
        busy = getattr(peer, "loaded", None) or any(x is peer for x in self.seats)
        if busy and "reconnected" not in (getattr(peer, "lost_why", "") or ""):
            self._note_drop(peer.dev or peer.name, peer.name)
        # 11-25 (DEVICE_RULES rule 6): a page killed right after its load finished, or by
        # its first work, leaves no crash marker (the load completed), so the host kept
        # handing it the same slice and an answer failed every time it died ("tonight").
        # Dying within LOAD_SETTLE_S of a load counts as a failed load of that size; twice
        # = a learned limit, like any other failed load.
        loaded = getattr(peer, "loaded", None)
        at = getattr(peer, "loaded_at", 0.0)
        alive_elsewhere = "reconnected" in (getattr(peer, "lost_why", "") or "")   # the page is fine
        if loaded and at and not alive_elsewhere and time.time() - at < LOAD_SETTLE_S:
            layers = loaded[2] - loaded[1]
            learned = self.limits.died_after_load(peer.dev, loaded[0], layers)
            log("device_died_after_load", name=peer.name, layers=layers,
                seconds=round(time.time() - at, 1), learned=learned,
                note="fewer layers from now on" if learned else "once is noted; twice is a limit")
        with self.cond:
            if self.peers.get(peer.name) is peer:
                del self.peers[peer.name]
            for i, seat in enumerate(self.seats):
                if seat is peer:
                    self.seats[i] = None
                    self.vacant_since[i] = time.time()
                    log("seat_open", worker=peer.name, layers=list(self.ranges[i]))
            self.last_change = time.time()
            self.cond.notify_all()

    # -- measuring --------------------------------------------------------------

    def _key(self, peer) -> str:
        return peer.dev or peer.name

    def _probe(self, peer, ceiling_mb: int | None = None) -> dict:
        cfg = self.cfg
        try:
            reply, _ = peer._call({"op": "probe", "token": self.token, "hidden": cfg.hidden,
                                   "ceiling_mb": ceiling_mb,
                                   "heads": cfg.heads, "kv_heads": cfg.kv_heads,
                                   "head_dim": cfg.head_dim, "intermediate": cfg.intermediate,
                                   "desktop_budget_mb": self.desktop_budget_mb or None,
                                   "bits": self.bits,
                                   "budgets": self.budgets or None,
                                   # Decision #180, decided by the memory spike: what a real
                                   # share needs (the page plans on 80% of what it held)
                                   "need_mb": self._need_mb(), "layer_mb": int(self.layer_bytes / 1e6) + 1,
                                   # tests/demos: cap the device memory test (NODATACENTERSJUSTFRIENDS_SPIKE_MAX_MB)
                                   "spike_max_mb": int(os.environ.get("NODATACENTERSJUSTFRIENDS_SPIKE_MAX_MB", "0")) or None},
                                  timeout=120, idle=60)
            result = {"ms_per_layer": float(reply["ms_per_layer"]),
                      "budget_mb": float(reply.get("budget_mb", 400)),
                      "kind": reply.get("kind"), "fell_back": reply.get("fell_back"),
                      "mem": reply.get("mem"), "ident": reply.get("ident"),
                      "scout": reply.get("scout_local"),
                      "storage_mb": reply.get("storage_mb")}
            # --budget KIND=MB applies to the kind the planner sees
            if result["kind"] in self.budgets:
                result["budget_mb"] = float(self.budgets[result["kind"]])
        except RuntimeError as exc:          # connected but cannot compute
            log("probe_failed", name=peer.name, error=str(exc), note="standby, 0 layers")
            result = {"ms_per_layer": 1e6, "budget_mb": 0.0, "kind": "no-gpu"}
        if result.get("fell_back") or result["kind"] == "no-gpu":
            self._retest_later(peer, "its graphics test failed at join")
        pings = []
        for _ in range(5):
            begin = time.perf_counter()
            peer._call({"op": "ping", "token": self.token}, timeout=15)
            pings.append((time.perf_counter() - begin) * 1000.0)
        # + ~2 ms the device spends encoding/submitting its GPU work per pass
        result["round_trip_ms"] = round(min(pings) + 2.0, 1)
        log("device_measured", name=peer.name, dev=peer.dev, **result)
        return result

    def _measure_one(self, peer) -> None:
        try:
            self._measure([peer])
        finally:
            self._probing.discard(peer.name)

    def _measure(self, peers) -> list:
        """Probe peers not measured yet (by device id, so reconnects are free)."""
        todo = [p for p in peers if self._key(p) not in self.measured]
        failed = []

        def run(peer):
            kept = self.limits.recall(peer.dev, self.model_id)
            backend = getattr(peer, "backend", "")
            if kept and backend:
                k = kept.get("kind") or ""
                was = "webgl" if k.endswith("-webgl") else "cpu" if k.endswith("-cpu") else "webgpu"
                if was != backend:                    # its graphics changed since: test again
                    kept = None
            if kept and backend:
                # known device (host restart, reconnect): no test, no visible tab needed
                self.measured[self._key(peer)] = kept
                log("device_remembered", name=peer.name, dev=peer.dev, ms_per_layer=kept.get("ms_per_layer"),
                    budget_mb=kept.get("budget_mb"), kind=kept.get("kind"))
                return
            try:
                self.measured[self._key(peer)] = self._probe(peer)
                self.limits.remember(peer.dev, self.model_id, self.measured[self._key(peer)])
            except Exception as exc:  # noqa: BLE001 - the device dropped
                log("probe_lost", name=peer.name, error=f"{type(exc).__name__}: {exc}")
                failed.append(peer.name)

        if todo:
            with ThreadPoolExecutor(max_workers=len(todo)) as pool:
                list(pool.map(run, todo))
        from .devices import kind_key

        for peer in peers:
            m = self.measured.get(self._key(peer))
            if m:
                peer.kind = m.get("kind")
                peer.ident = m.get("ident")
                # crash lessons are shared by same kind AND same model only
                self.limits.set_kind(peer.dev, kind_key(peer.kind, peer.ident))
                if not getattr(peer, "verdict_done", False):   # once per connection
                    peer.verdict_done = True
                    self._spike_verdict(peer)
        return failed

    def _step_up(self) -> bool:
        """The crew can't form: ask graphics-chip devices whose memory test stopped at the
        browser's guess (not at a real limit) to test higher (STEP_UP_MAX_MB), once an hour
        each. GPU memory running out is an error in the browser's GPU process, not a crashed
        tab, so this never strands a page. True if any device can now hold more."""
        now, raised = time.time(), False
        self._stepped = getattr(self, "_stepped", {})
        for peer in self._alive_peers():
            m = self.measured.get(self._key(peer)) or {}
            mem = m.get("mem") or {}
            kind = m.get("kind") or ""
            if (kind != "desktop" or mem.get("stop") != "ceiling" or not mem.get("tested_mb")
                    or mem["tested_mb"] >= STEP_UP_MAX_MB or now - self._stepped.get(peer.dev, 0) < 3600
                    or getattr(peer, "loaded", None) or any(x is peer for x in self.seats)):
                continue
            self._stepped[peer.dev] = now
            want = min(STEP_UP_MAX_MB, int(mem["tested_mb"] * 1.6))
            try:
                new = self._probe(peer, ceiling_mb=want)
            except Exception as exc:  # noqa: BLE001 - it dropped: the plan carries on without it
                log("step_up_failed", name=peer.name, error=f"{type(exc).__name__}: {exc}"[:160])
                continue
            log("device_stepped_up", name=peer.name, dev=peer.dev, was_mb=m.get("budget_mb"),
                now_mb=new.get("budget_mb"), tested_mb=(new.get("mem") or {}).get("tested_mb"))
            if new.get("budget_mb", 0) > m.get("budget_mb", 0):
                self.measured[self._key(peer)] = new
                self.limits.remember(peer.dev, self.model_id, new)
                raised = True
        return raised

    def _need_mb(self) -> int:
        from .planner import min_layers

        return int(min_layers(self.cfg.layers) * self.layer_bytes / 1e6 / 0.8) + 1

    def _spike_verdict(self, peer) -> None:
        """Decision #180 straight from the memory spike, seconds after joining: a device
        that can't hold a real share is a helper from now on. Nothing is loaded and
        nothing has to fail first. (Speed is relative to the pool, so that half of the
        rule is decided by the plan.)"""
        from .planner import min_layers

        need = min_layers(self.cfg.layers)
        can = self._max_layers(peer, resting_counts=False)   # resting is temporary, this verdict is not
        if can >= need:
            return
        why = (f"holds {can} layer(s) of {self.cfg.layers}; a real share is {need}")
        self._no_layers[peer.name] = why
        log("device_weak", name=peer.name, dev=peer.dev, can=can, need=need,
            seconds_since_join=round(time.time() - peer.joined, 1),
            note="decided by the memory spike: never loads layers, helps instead")
        self._tell(peer, {"op": "role", "role": "helper", "why": why})

    def _tell(self, peer, header: dict) -> bool:
        """A frame that needs no reply (role, relayed WebRTC signals)."""
        from .protocol import send_frame

        if not peer.alive or not peer.send_lock.acquire(timeout=5):
            return False
        try:
            send_frame(peer.conn.sock, header)
            return True
        except Exception:  # noqa: BLE001 - the socket is gone; its reader notices
            return False
        finally:
            peer.send_lock.release()

    # 11-26 (Butch: "we should check to see if it has re-joined the crew but not keep trying
    # to force layers on it"): a sleeping laptop wakes for a moment, reconnects, takes
    # layers, and is gone again - and the crew re-plans every time. A device that dropped
    # (while loading or serving) in the last DROP_MEMORY_S must stay connected STEADY_S
    # before it carries layers again; meanwhile it can help (seeding, checks). New
    # devices carry at once.
    def _note_flaky(self, names) -> None:
        for name in names:
            peer = self.peers.get(name)
            if peer is not None and peer.alive:
                continue            # still connected (e.g. it held fewer layers): not a drop
            self._note_drop((peer.dev if peer else "") or name, name)

    def _note_drop(self, dev: str, name: str) -> None:
        self._drops = getattr(self, "_drops", {})
        now = time.time()
        self._drops[dev] = now
        # several devices dropping within seconds = the host's own link (11-26: a Cloudflare
        # tunnel blip dropped everyone at once), not the devices: nobody goes on probation
        together = [d for d, t in self._drops.items() if now - t < MASS_DROP_S]
        if len(together) >= 2:
            for d in together:
                self._drops.pop(d, None)
            log("host_link_blip", devices=len(together), note="everyone dropped at once: no probation")
            return
        log("device_on_probation", name=name, dev=dev, minutes=STEADY_S // 60,
            note="dropped out: layers again only after it stays connected a while")

    def _resting(self, peer) -> bool:
        dropped = getattr(self, "_drops", {}).get(peer.dev or peer.name, 0)
        if not dropped or time.time() - dropped > DROP_MEMORY_S:
            return False
        joined = getattr(peer, "joined", 0) or 0
        return joined <= dropped + 1 or time.time() - joined < STEADY_S

    def _max_layers(self, peer, use_kind: bool = True, resting_counts: bool = True) -> int:
        if resting_counts and self._resting(peer):
            return 0
        m = self.measured[self._key(peer)]
        budget_layers = int(m["budget_mb"] * 1e6 // self.layer_bytes)
        return self.limits.cap(peer.dev, self.model_id, budget_layers, m.get("kind"),
                               use_kind=use_kind)

    def _may_carry(self, peer) -> bool:
        """Decision #180 against the devices serving now (a standby taking a seat)."""
        from .planner import Device, carries_layers

        pool = [p for p in self.seats if p is not None and p.alive] + [peer]
        devs = [Device(p.name, self.measured[self._key(p)]["ms_per_layer"], self._max_layers(p),
                       self.measured[self._key(p)]["round_trip_ms"])
                for p in pool if self._key(p) in self.measured]
        return not carries_layers(devs, self.cfg.layers).get(peer.name, "")

    def _retest_later(self, peer, why: str) -> None:
        """11-26: a device whose GPU failed its test (left on a fallback engine or with
        none) is re-tested by reloading its page later: nobody may be there to do it, and
        GPUs that fail once (a driver reset) often work after a fresh start. Only while it
        carries no layers (a reload drops a seat), and at most once per RETEST_S."""
        def go():
            if not peer.alive:
                return
            seated = any(p is peer for p in self.seats if p is not None)
            if seated:                       # carrying layers on its fallback: leave it
                return
            log("device_retest", name=peer.name, dev=peer.dev, why=why)
            self._tell(peer, {"op": "reload", "why": why})
        tries = self.__dict__.setdefault("_retests", {})
        n = tries.get(peer.dev or peer.name, 0)
        tries[peer.dev or peer.name] = n + 1
        t = threading.Timer(min(RETEST_S * 2 ** n, 24 * 3600), go)
        t.daemon = True
        t.start()

    def _mac_info(self):
        if self._mac_cache is None:
            import torch

            from .host import mac_dtype, mac_layer_budget, mac_ms_per_layer

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = mac_dtype(self.cfg, self.cfg.layers, device)
            ms = mac_ms_per_layer(self.model_path, self.cfg, device, dtype)
            # the speed check times float16 layers; with --bits 4 the Mac runs Q4
            # layers ~2.7x faster (11-18: check 8.9 ms, real 3.25 ms per 14B layer)
            if os.environ.get("NODATACENTERSJUSTFRIENDS_MAC_MS"):
                ms = float(os.environ["NODATACENTERSJUSTFRIENDS_MAC_MS"])
            fit = mac_layer_budget(self.cfg, dtype)      # measured free memory (mesh/memguard.py)
            cap = min(self.mac_max_layers, fit) if self.mac_max_layers else fit
            self._mac_cache = (ms, min(cap, self.cfg.layers), dtype)
        return self._mac_cache

    # -- planning ------------------------------------------------------------

    def _scout_devices(self, peers):
        """Planner devices sized for Scout's small model: its own timing when the
        device measured one (the Scout-on-this-device check), else the crew
        timing scaled by layer size; memory from the same budget, per-model limits."""
        from .planner import Device

        L = self.light["cfg"].layers
        ratio = self.light["layer_bytes"] / max(1, self.layer_bytes)
        out = []
        for p in peers:
            m = self.measured.get(self._key(p))
            if not m or m.get("budget_mb", 0) <= 0:
                continue
            sc = m.get("scout") or {}
            ms = (sc["ms_per_token"] / (1.1 * L)) if sc.get("ms_per_token") else m["ms_per_layer"] * ratio
            if sc.get("ok"):
                # it runs Scout for itself: it serves the pool from that copy (all
                # layers, no extra weights), and keeps its crew slice too
                cap = L
            else:
                cap = self.limits.cap(p.dev, self.light["model_id"],
                                      int(m["budget_mb"] * 1e6 // self.light["layer_bytes"]), m.get("kind"))
            out.append(Device(p.name, max(0.05, ms), cap, m["round_trip_ms"]))
        return out

    def _runs_scout(self, name, peers) -> bool:
        p = next((x for x in peers if x.name == name), None)
        m = self.measured.get(self._key(p)) if p else None
        return bool(m and (m.get("scout") or {}).get("ok"))

    def _plan_scout(self, peers):
        from .planner import plan_scout

        def crew_ok(taken):
            taken = {n for n in taken if not self._runs_scout(n, peers)}
            rest = [p for p in peers if p.name not in taken]
            try:
                self._plan(rest, quiet=True)
                return True
            except PlanWaiting:
                return False

        pick = plan_scout(self._scout_devices(peers), self.light["cfg"].layers, crew_ok)
        log("scout_plan", pool=pick, note="host Mac's Scout answers" if pick is None else "Scout runs on these devices")
        return pick

    def _plan(self, peers, quiet: bool = False):
        from .host import match_saved_same_size
        from .planner import (Device, PlanError, plan_latency, plan_throughput,
                              ranges_from_plan)

        from .planner import carries_layers, min_layers

        mac_ms, mac_cap, _ = self._mac_info()
        def devices_for(use_kind):
            devs = [Device(p.name, self.measured[self._key(p)]["ms_per_layer"],
                           self._max_layers(p, use_kind),
                           self.measured[self._key(p)]["round_trip_ms"]) for p in peers]
            # Decision #180: a device under the minimum share, or far slower than the
            # fastest, never carries layers (it stays connected for seeding/checking)
            why = carries_layers(devs, self.cfg.layers)
            for p in peers:
                if self.limits.math_banned(p.dev, self.model_id):
                    why[p.name] = "failed the math check in the last day"
            for d in devs:
                if why[d.name]:
                    if not quiet and self._no_layers.get(d.name) != why[d.name]:
                        log("device_no_layers", name=d.name, why=why[d.name],
                            note="stays connected; weak devices seed and check, not compute")
                        peer = next((p for p in peers if p.name == d.name), None)
                        if peer is not None and d.name not in self._no_layers:   # not told by the spike
                            self._tell(peer, {"op": "role", "role": "helper", "why": why[d.name]})
                    self._no_layers[d.name] = why[d.name]
                    d.max_layers = 0
                else:
                    self._no_layers.pop(d.name, None)
            return devs

        # Never plan a device above what a same-kind sibling crashed at: that
        # risks a second crash, and two in a row needs a person to reload the
        # page (11-17). If it does not fit, say so and wait.
        devices = devices_for(True)
        try:
            if self.objective == "throughput":
                plan = plan_throughput(devices, self.cfg.layers, mac_ms, mac_cap,
                                       head_ms=float(os.environ.get("NODATACENTERSJUSTFRIENDS_HEAD_MS", "5")),
                                       min_slice=min_layers(self.cfg.layers))
            else:
                plan = plan_latency(devices, self.cfg.layers, mac_ms, mac_cap,
                                    min_slice=min_layers(self.cfg.layers))
        except PlanError as exc:
            held = sum(min(d.max_layers, self.cfg.layers) for d in devices) + mac_cap
            skipped = sum(1 for d in devices if d.name in self._no_layers)
            raise PlanWaiting(f"{exc}; short by {self.cfg.layers - held} layer(s): "
                              f"add a strong device"
                              + (f" ({skipped} connected device(s) are too small or slow to "
                                 f"carry layers)" if skipped else "")) from exc
        names, ranges, local_start = ranges_from_plan(plan, [d.name for d in devices])
        have = {}
        for p in peers:
            have[p.name] = set(p.have)
            if p.loaded and p.loaded[0] == self.model_id:
                have[p.name].add(f"{self.model_id}:{p.loaded[1]}-{p.loaded[2]}")
        names = match_saved_same_size(names, ranges, have, self.model_id)
        if quiet:
            return names, ranges, local_start
        log("plan", mac_ms_per_layer=round(mac_ms, 2), mac_max_layers=mac_cap,
            mac_layers=plan["mac_layers"], predicted_ms_per_token=plan["ms_per_token"],
            objective=self.objective, bottleneck_ms=plan.get("bottleneck_ms"),
            devices={d.name: {"layers": plan["layers"][d.name], "ms_per_layer": d.ms_per_layer,
                              "max_layers": d.max_layers, "round_trip_ms": d.round_trip_ms}
                     for d in devices})
        return names, ranges, local_start

    # -- loading -------------------------------------------------------------

    def _load(self, peer, span, scout: bool = False) -> None:
        start, end = span
        model_id = self.light["model_id"] if scout else self.model_id
        attr = "loaded_scout" if scout else "loaded"        # a device can hold both
        if getattr(peer, attr, None) == (model_id, start, end):
            return
        header = {"op": "hello", "proto": 1, "token": self.token,
                  "name": peer.name, "model": model_id,
                  "start": start, "end": end, "session": "probe",
                  # throwaway GPU work between turns: OFF unless NODATACENTERSJUSTFRIENDS_WARM=1 (Butch 11-18: real work only)
                  "warm": os.environ.get("NODATACENTERSJUSTFRIENDS_WARM", "0") == "1",
                  # room for this many tokens of one conversation (prompt + answer); the
                  # host never sends more (mesh/friends.py trims). 11-21: devices used a
                  # silent 1,024 default and a long follow-up came back as "!!!!"
                  "max_ctx": CREW_CTX}
        if scout:                       # slices of Scout's small model (/shard?model=...)
            header.update(shard_model=Path(self.light["path"]).name, pool="scout")
        else:                           # helpers holding these layers (seeding, #180)
            from . import seeding

            header.update(seeds=self._seed_holders(range(start, end), peer), ice=seeding.ICE)
        reply, _ = peer._call(header, timeout=3600, idle=self.load_idle)
        setattr(peer, attr, (model_id, start, end))
        if not scout:
            peer.loaded_at = time.time()      # a death soon after this counts against the load
            self._schedule_check(peer, (start, end), "load")
        # the page can take several conversations' rows in one frame (11-25 batching)
        setattr(peer, "multi_scout" if scout else "multi", bool(reply.get("multi")))
        peer.have.add(f"{model_id}:{start}-{end}")
        self.limits.loaded(peer.dev, model_id, end - start)
        log("worker_hello", name=peer.name, layers=[start, end], device=reply.get("device"),
            pool="scout" if scout else "crew", shared=bool(reply.get("shared")),
            source=reply.get("from"))       # bytes from the host / helpers / its own saved copy

    def _load_all(self, pairs) -> list[str]:
        failed = []

        def run(pair):
            peer, span = pair[0], pair[1]
            scout = len(pair) > 2 and pair[2]
            model_id = self.light["model_id"] if scout else self.model_id
            try:
                self._load(peer, span, scout)
            except Exception as exc:  # noqa: BLE001
                import re as _re

                part = _re.search(r"partial:(\d+)", str(exc))
                if part:
                    # the device stopped itself before trouble and is still here:
                    # plan again with what it proved (its layers stay saved on it)
                    held = int(part.group(1))
                    why_txt = str(exc).split(":", 3)[-1].strip()
                    if "slower" in why_txt:
                        # a slowdown is a soft signal: a big download or other work on the
                        # device looks the same as memory pressure (11-22: the PC slowed during
                        # a 124 GB download and was cut from 42 layers to 3). Learn it only if
                        # it happens twice at the same size, like any other failed load.
                        if held:
                            self.limits.loaded(peer.dev, model_id, held)
                        if self.limits.load_failed(peer.dev, model_id, span[1] - span[0]):
                            log("device_limit_learned", name=peer.name, layers=span[1] - span[0],
                                note="slowed twice at this size: fewer layers from now on")
                    else:
                        self.limits.crashed(peer.dev, model_id, held + 1, precise=True)
                        if held:
                            self.limits.loaded(peer.dev, model_id, held)
                    log("device_partial", name=peer.name, asked=span[1] - span[0], held=held,
                        why=str(exc).split(":", 3)[-1].strip())
                    failed.append(peer.name)
                    return
                log("worker_failed", name=peer.name, error=f"{type(exc).__name__}: {exc}")
                failed.append(peer.name)
                # the host's own trouble is not the device's limit (11-21: a Cloudflare
                # timeout while the host cut layers, HTTP 524, was learned as the PC
                # "crashing" at 35 layers and held it back afterwards)
                host_side = re.search(r"HTTP 5\d\d|shard manifest|short of memory", str(exc))
                # a device that stays connected but never answers stalled (throttled tab, stuck
                # GPU queue); out-of-memory kills the page and drops the connection instead.
                # 11-22: an hour-long stall on the PC was learned as "crashed at 41", leaving
                # the 30B one layer short.
                stalled = re.search(r"did not answer request", str(exc))
                if host_side:
                    log("load_failed_host_side", name=peer.name, note="not counted against the device")
                elif stalled:
                    log("load_stalled", name=peer.name, note="stalled, not a memory crash: not counted")
                elif self.limits.load_failed(peer.dev, model_id, span[1] - span[0]):
                    log("device_limit_learned", name=peer.name, layers=span[1] - span[0],
                        note="failed twice at this size: fewer layers from now on")
                if peer.alive:
                    peer._lost(f"load failed: {exc}")

        if pairs:
            with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
                list(pool.map(run, pairs))
        return failed

    def _build_local(self, local_start: int) -> None:
        if self.local is not None and self.local_start == local_start:
            return
        import gc

        import torch

        from .host import build_local_stage

        if self.local is not None:           # free the old Mac layers first
            if self.pipeline is not None:
                self.pipeline.stages = [s for s in self.pipeline.stages if s is not self.local]
            self.local = None
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        self.local = build_local_stage(self.model_path, self.cfg, local_start)
        self.local_start = local_start

    # -- the main loop -------------------------------------------------------

    def _alive_peers(self):
        with self.lock:
            return sorted((p for p in self.peers.values() if p.alive),
                          key=lambda p: (p.joined, p.name))

    def _wait_ready(self) -> None:
        with self.cond:
            while True:
                alive = [p for p in self.peers.values() if p.alive]
                quiet = time.time() - self.last_change
                if len(alive) >= self.min_workers and quiet >= self.settle:
                    return
                self.status = (f"waiting for devices ({len(alive)} connected, "
                               f"need {self.min_workers})")
                self.cond.wait(0.5)

    def _wait_change(self, since: float) -> None:
        with self.cond:
            while self.last_change <= since:
                self.cond.wait(1.0)

    def build(self) -> None:
        """Measure, plan, load and publish. Holds the chat lock: no prompt runs
        while layers move."""
        self.building = True
        try:
            self._build()
        finally:
            self.building = False
            with self.cond:
                self.cond.notify_all()

    def _build(self) -> None:
        with self.state.chat_lock:
            self.status = "measuring devices"
            peers = self._alive_peers()
            lost = self._measure(peers)
            if lost:
                raise LoadFailed(lost)
            peers = [p for p in peers if p.alive]
            self.status = "planning"
            # NODATACENTERSJUSTFRIENDS_SCOUT_POOL=0 (benchmarks): no Scout pool, every device is crew
            pool_on = os.environ.get("NODATACENTERSJUSTFRIENDS_SCOUT_POOL", "1") != "0"
            scout = self._plan_scout(peers) if self.light and pool_on else None
            # a pool device leaves the crew only if it had to load Scout into its
            # crew memory; one that runs Scout for itself serves both
            taken = {n for n in (scout["names"] if scout else []) if not self._runs_scout(n, peers)}
            names, ranges, local_start = self._plan([p for p in peers if p.name not in taken])
            by_name = {p.name: p for p in peers}
            self.status = "loading layers"
            pairs = [(by_name[n], span) for n, span in zip(names, ranges)]
            if scout:
                pairs += [(by_name[n], span, True) for n, span in zip(scout["names"], scout["ranges"])]
            failed = self._load_all(pairs)
            if failed:
                raise LoadFailed(failed)
            self.status = "loading this Mac's layers"
            self._build_local(local_start)
            stages = [by_name[n] for n in names]
            # 11-25: a device that died after its load but before this point was published
            # into the chain; its seat never started the grace clock, so the host never
            # re-planned and every answer waited on a dead seat. Re-plan now instead.
            dead = [p.name for p in stages if not p.alive]
            if dead:
                raise LoadFailed(dead)
            for peer, span in zip(stages, ranges):
                peer.layers = span
            with self.cond:
                self.seats = list(stages)
                self.seat_names = list(names)
                self.seat_devs = [p.dev for p in stages]
                self.ranges = list(ranges)
                self.vacant_since = {}
            self._publish(stages)
            self._publish_scout([by_name[n] for n in scout["names"]] if scout else [],
                                scout["ranges"] if scout else [], scout)
        self.status = "ready"
        log("chat_ready", stages=[{"name": s.name, "layers": list(s.layers)}
                                  for s in self.pipeline.stages])

    def _publish(self, stages) -> None:
        import torch

        from .host import HostPipeline

        everything = list(stages) + [self.local]
        if self.pipeline is None:
            Pipe = type("FleetPipeline", (FleetPipelineMixin, HostPipeline), {})
            self.pipeline = Pipe(everything, self.cfg)
            self.pipeline.fleet = self
            # answers decoding at once share one trip per stage (11-25 Deep Brief waves)
            self.pipeline.batching = os.environ.get("NODATACENTERSJUSTFRIENDS_BATCH", "1") != "0"
        else:
            self.pipeline.stages = everything
        self.state.pipeline = self.pipeline
        self.state.model_id = self.model_id
        if self.coordinator is None:
            from .coordinator import Coordinator

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.coordinator = Coordinator(self.model_path, self.pipeline, device=device,
                                           dtype=torch.float32)
        self.state.coordinator = self.coordinator
        log("pipeline", stages=[{"name": s.name, "layers": list(s.layers)}
                                for s in self.pipeline.stages])

    def _publish_scout(self, stages, ranges, pick) -> None:
        """Scout's pool goes live (or away): the friends job board answers through
        state.scout_pool when it is set, else through the host Mac's Scout."""
        with self.cond:
            self.scout_seats, self.scout_ranges = list(stages), list(ranges)
            self.scout_names = [p.name for p in stages]
        if not stages:
            self.state.scout_pool = None
            return
        import torch

        from .coordinator import Coordinator
        from .host import HostPipeline

        wrapped = [ScoutStage(p, r) for p, r in zip(stages, ranges)]
        if self.scout_pipeline is None:
            Pipe = type("ScoutPipeline", (ScoutPipelineMixin, HostPipeline), {})
            self.scout_pipeline = Pipe(wrapped, self.light["cfg"])
            self.scout_pipeline.fleet = self
        else:
            self.scout_pipeline.stages = wrapped
        if self.scout_coordinator is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.scout_coordinator = Coordinator(self.light["path"], self.scout_pipeline, device=device,
                                                 dtype=torch.float32)
        self.state.scout_pool = self.scout_coordinator
        self.state.scout_pool_info = {"devices": [p.name for p in stages],
                                      "ms_per_token": pick.get("ms_per_token") if pick else None}
        log("scout_pool", stages=[{"name": p.name, "layers": list(r)} for p, r in zip(stages, ranges)])

    # -- seeding (Decision #180) ---------------------------------------------------

    def _relay(self, src, header: dict) -> None:
        """A WebRTC offer or answer from one device to another, passed on unchanged.
        Only names the host knows; nothing else goes through."""
        target = self.peers.get(str(header.get("to", ""))[:40])
        if target is None or target is src or header.get("kind") not in ("offer", "answer"):
            return
        if getattr(src, "code", "") != getattr(target, "code", ""):     # mixed versions never link
            return
        sdp = str(header.get("sdp", ""))
        if len(sdp) > 20000:
            return
        relay = header.get("purpose") == "relay"
        seated = lambda peer: any(p is peer for p in self.seats)
        if header["kind"] == "offer":
            # a device carrying layers is never asked to hand pieces over; the only
            # link between two of them is the chain (relay), and only for seated pairs
            if relay and not (seated(src) and seated(target)):
                return
            if not relay and seated(target):
                return
        self._tell(target, {"op": "rtc", "kind": header["kind"], "sid": str(header.get("sid", ""))[:40],
                            "sdp": sdp, "from": src.name, **({"purpose": "relay"} if relay else {})})

    def _seed_holders(self, layers, exclude) -> dict:
        """layer -> devices that can hand it over: connected, not carrying layers right
        now (their link is busy with answers), not banned."""
        from . import seeding

        with self.lock:
            seated = {id(p) for p in self.seats if p is not None}
            devices = {p.name: p.have for p in self.peers.values()
                       if p.alive and p is not exclude and id(p) not in seated
                       and not self.limits.math_banned(p.dev, self.model_id)}
        return seeding.holders(layers, devices, self.model_id)

    def _seed_round(self) -> None:
        """Every heartbeat: give idle helpers the crew's layer pieces to keep, until
        each layer the devices carry has seeding.COPIES holders."""
        from . import seeding

        if os.environ.get("NODATACENTERSJUSTFRIENDS_SEEDING", "1") == "0":
            return
        with self.lock:
            spans = [r for p, r in zip(self.seats, self.ranges) if p is not None]
            seated = {id(p) for p in self.seats if p is not None}
            helpers = [p for p in self.peers.values() if p.alive and id(p) not in seated
                       and p.name in self._no_layers and self._key(p) in self.measured
                       and not self.limits.math_banned(p.dev, self.model_id)]
        layers = sorted({layer for a, b in spans for layer in range(a, b)})
        if not layers or not helpers:
            return
        layer_mb = self.layer_bytes / 1e6
        info = {}
        for p in helpers:
            storage = self.measured[self._key(p)].get("storage_mb")
            free = (seeding.UNKNOWN_STORAGE_MB if storage is None else float(storage)) - getattr(p, "kept_mb", 0.0)
            info[p.name] = {"have": {layer for layer in layers if seeding.piece(self.model_id, layer) in p.have}
                                    | set(getattr(p, "seeding_layers", ())),      # in flight counts
                            "free_mb": 0.0 if getattr(p, "helper_busy", False) else free}
        by_name = {p.name: p for p in helpers}
        for name, todo in seeding.assign(layers, info, layer_mb).items():
            peer = by_name[name]
            peer.helper_busy = True
            threading.Thread(target=self._seed_job, args=(peer, todo), daemon=True).start()

    def _seed_job(self, peer, layers) -> None:
        from . import seeding

        begin = time.time()
        peer.seeding_layers = list(layers)
        try:
            reply, _ = peer._call({"op": "seed", "layers": layers, "ice": seeding.ICE,
                                   "seeds": self._seed_holders(layers, peer)}, timeout=3600, idle=120)
            before = len(peer.have)
            peer.have.update(reply.get("have") or [])
            peer.kept_mb = getattr(peer, "kept_mb", 0.0) + max(0, len(peer.have) - before) * self.layer_bytes / 1e6
            log("seeded", name=peer.name, layers=reply.get("layers"), asked=layers,
                holds=seeding.held(peer.have, self.model_id),
                seconds=round(time.time() - begin, 1))
        except Exception as exc:  # noqa: BLE001 - next round tries again
            log("seed_failed", name=peer.name, layers=layers, error=f"{type(exc).__name__}: {exc}"[:200])
        finally:
            peer.seeding_layers = []
            peer.helper_busy = False

    # -- math check (DEVICE_RULES gap 3) ------------------------------------------

    def _schedule_check(self, peer, span, why: str) -> None:
        if os.environ.get("NODATACENTERSJUSTFRIENDS_MATHCHECK", "1") == "0":
            return
        threading.Thread(target=self._check_math, args=(peer, span, why), daemon=True).start()

    def _check_math(self, peer, span, why: str) -> None:
        """Rows this device really received (shuffled, topped up with random ones) go
        through its slice. A helper device (#180) computes the same slice one layer at a
        time; if they agree, done. If they disagree, or no helper is free, the host
        computes its own reference and decides who is wrong. Wrong = dropped and no
        layers for a day; an error (busy, dropped) is skipped and retried next round."""
        from . import mathcheck

        start, end = span
        if not peer.alive or getattr(peer, "loaded", None) != (self.model_id, start, end):
            return
        helper = self._helper_for_check(peer, (start, end))
        if helper is None:
            # 11-25: no helper -> the cached fixed check (computed once per slice). A
            # fresh reference for random rows costs the host every layer of the slice
            # each time (on the live host: 44 x 30B layers, memory swinging 1-3 GB, the
            # watchdog stopped the host). Unpredictable checks need a helper.
            self._check_fixed(peer, span, why)
            return
        x = mathcheck.check_input(list(getattr(peer, "recent_rows", [])), self.cfg.hidden)
        try:
            got = mathcheck.run_on(peer, x)
        except Exception as exc:  # noqa: BLE001 - no verdict, not a failure
            helper.helper_busy = False
            log("math_check_skipped", name=peer.name, why=why, error=f"{type(exc).__name__}: {exc}"[:200])
            return
        peer.math_checked = time.time()
        if helper is not None:
            try:
                from . import seeding

                theirs = mathcheck.run_on_helper(helper, self.model_id, start, end, x,
                                                 extra={"seeds": self._seed_holders(range(start, end), helper),
                                                        "ice": seeding.ICE})
                v = mathcheck.verdict(got, theirs)
                if v["ok"]:
                    log("math_check", name=peer.name, dev=peer.dev, layers=[start, end], why=why,
                        by=helper.name, **v)
                    return
                log("math_check_disagree", name=peer.name, helper=helper.name, layers=[start, end], **v,
                    note="the host computes its own reference to decide who is wrong")
            except Exception as exc:  # noqa: BLE001 - the helper failed: the cached fixed check instead
                log("helper_check_failed", helper=helper.name, error=f"{type(exc).__name__}: {exc}"[:200])
                helper.helper_busy = False
                self._check_fixed(peer, span, why)
                return
            finally:
                helper.helper_busy = False
        else:
            theirs = None
        try:
            want = mathcheck.compute(self.model_path, self.cfg, start, end, self.bits, x)
        except Exception as exc:  # noqa: BLE001
            log("math_check_skipped", name=peer.name, why=why, error=f"{type(exc).__name__}: {exc}"[:200])
            return
        v = mathcheck.verdict(got, want)
        log("math_check", name=peer.name, dev=peer.dev, layers=[start, end], why=why, by="host", **v)
        self._judge(peer, (start, end), v, "its answers would be wrong")
        if theirs is not None:
            self._judge(helper, (start, end), mathcheck.verdict(theirs, want), "its checks would be wrong")

    def _check_fixed(self, peer, span, why: str) -> None:
        from . import mathcheck

        start, end = span
        try:
            x, want = mathcheck.fixed_case(self.model_path, self.cfg, self.model_id, start, end, self.bits)
            if not peer.alive or getattr(peer, "loaded", None) != (self.model_id, start, end):
                return
            got = mathcheck.run_on(peer, x)
        except Exception as exc:  # noqa: BLE001
            log("math_check_skipped", name=peer.name, why=why, error=f"{type(exc).__name__}: {exc}"[:200])
            return
        peer.math_checked = time.time()
        v = mathcheck.verdict(got, want)
        log("math_check", name=peer.name, dev=peer.dev, layers=[start, end], why=why, by="host-fixed", **v)
        self._judge(peer, span, v, "its answers would be wrong", fixed=True)

    def _judge(self, peer, span, v: dict, why: str, fixed: bool = False) -> None:
        """ok -> clear strikes; far off -> ban; near the line -> strike + check again soon
        (the fixed case gives the same answer every time: near the line there = pass)."""
        if v["ok"]:
            peer.near_misses = 0
            return
        cos, rel = v.get("cosine"), v.get("relative_l2")
        near = cos is not None and rel is not None and cos >= NEAR_COS and rel <= NEAR_REL
        if near and fixed:
            log("math_check_near", name=peer.name, dev=peer.dev, layers=list(span), fixed=True,
                note="close to the line on the fixed case: passes")
            return
        peer.near_misses = getattr(peer, "near_misses", 0) + 1
        if not near or peer.near_misses >= NEAR_STRIKES:
            self._ban_math(peer, span, why)
            return
        log("math_check_near", name=peer.name, dev=peer.dev, layers=list(span), strikes=peer.near_misses,
            note=f"close to the line, not wrong: checking again in {NEAR_RECHECK_S}s with another input")
        t = threading.Timer(NEAR_RECHECK_S, self._schedule_check, args=(peer, tuple(span), "near"))
        t.daemon = True
        t.start()

    def _ban_math(self, peer, span, why: str) -> None:
        self.limits.bad_math(peer.dev, self.model_id)
        log("device_failed_math", name=peer.name, dev=peer.dev, layers=list(span),
            note=f"{why}: dropped, no layers or helper jobs for a day")
        if peer.alive:
            peer._lost("failed the math check")

    def _helper_for_check(self, peer, span):
        """A free helper that can hold one layer, never the device being checked.
        The same helper keeps checking the same slice, so its saved one-layer pieces
        are reused (only the first check of a slice downloads it)."""
        with self.lock:
            helpers = [p for p in self.peers.values() if p.alive and p is not peer
                       and p.name in self._no_layers and not getattr(p, "helper_busy", False)
                       and self._key(p) in self.measured
                       and not self.limits.math_banned(p.dev, self.model_id)]
        helpers = [p for p in helpers if self._max_layers(p) >= 1]
        if not helpers:
            return None
        from .seeding import piece

        # the helper already keeping these layers (no download), then the one that
        # checked them last, then the fastest
        helpers.sort(key=lambda p: (sum(piece(self.model_id, l) not in p.have for l in range(*span)),
                                    getattr(p, "checks_span", None) != span,
                                    self.measured[self._key(p)]["ms_per_layer"]))
        pick = helpers[0]
        pick.helper_busy = True
        pick.checks_span = span
        return pick

    def _recheck(self) -> None:
        """Every CHECK_EVERY_S, re-check serving devices while no answer is running."""
        slots = getattr(self.state, "chat_slots", None)
        if slots is not None and slots._value != slots._initial_value:
            return
        with self.lock:
            serving = [(p, p.layers) for p in self.seats if p is not None and p.alive]
        now = time.time()
        for peer, span in serving:
            if now - getattr(peer, "math_checked", now) >= CHECK_EVERY_S:
                peer.math_checked = now
                self._schedule_check(peer, span, "repeat")

    def _heartbeat(self) -> None:
        """Every 15 s send each peer a heartbeat frame (no reply), also while
        it is loading: a page that hears nothing for 45 s, busy or not,
        reconnects by itself (11-17: a phone lost its connection mid-download,
        e.g. moving between mesh Wi-Fi nodes, and sat there until reloaded)."""
        from .protocol import send_frame

        while True:
            time.sleep(15)
            try:
                self._recheck()
                self._seed_round()
            except Exception:  # noqa: BLE001 - the heartbeat must keep going
                pass
            with self.lock:
                peers = [p for p in self.peers.values() if p.alive]
            for peer in peers:
                if not peer.send_lock.acquire(timeout=5):
                    continue                  # a frame is going out right now
                try:
                    send_frame(peer.conn.sock, {"op": "heartbeat"})
                except Exception as exc:  # noqa: BLE001 - the socket is gone
                    threading.Thread(target=peer._lost, args=(f"heartbeat: {exc}",),
                                     daemon=True).start()
                finally:
                    peer.send_lock.release()

    def run(self) -> None:
        threading.Thread(target=self._heartbeat, daemon=True).start()
        while True:
            self._wait_ready()
            mark = self.last_change
            try:
                self.build()
            except PlanWaiting as exc:
                if self._step_up():        # 11-26: short -> devices test higher, plan again
                    continue
                self.building = False      # nothing to wait for: the crew can't form yet
                with self.cond:
                    self.cond.notify_all()
                self.status = "waiting for more devices: " + str(exc)
                log("plan_waiting", error=str(exc))
                self._wait_change(mark)
                continue
            except LoadFailed as exc:
                self._note_flaky(exc.names)
                self.status = "a device dropped while loading; re-planning"
                log("load_failed", workers=exc.names,
                    note="re-planning with the devices that are connected")
                continue
            # --workers only gates the first start; later re-plans use whoever is
            # left (the planner says if that is not enough memory)
            self.min_workers = 1
            self._supervise()
            self.building = True       # answers waiting on a dropped seat keep waiting (gap 4)
            log("replanning", reason=self.status)

    def _supervise(self) -> None:
        """Keep every seat filled; return when a full re-plan is needed."""
        while True:
            if any(p is None or not p.alive for p in self.scout_seats):
                # a Scout pool device dropped: the host Mac's Scout answers until
                # the re-plan puts a pool back together
                self.state.scout_pool = None
                self.status = "a Scout pool device dropped; re-planning"
                log("scout_pool_lost", devices=self.scout_names)
                with self.cond:
                    self.scout_seats = []
                return
            with self.cond:
                self.cond.wait(1.0)
                vacant = [i for i, p in enumerate(self.seats)
                          if (p is None or not p.alive) and i not in self.filling]
                for i in vacant:                     # a seat that died unseen starts its clock now
                    self.vacant_since.setdefault(i, time.time())
                busy_now = {id(p) for p in self.seats if p is not None}
                fresh = [p for p in self.peers.values() if p.alive and id(p) not in busy_now
                         and self._key(p) not in self.measured and p.name not in self._probing]
            # a device that joins a crew that is already running gets its check at
            # once (11-21: it was only measured when a seat fell empty, so a phone sat
            # on "connecting…" and was never counted as contributing)
            for p in fresh:
                self._probing.add(p.name)
                threading.Thread(target=self._measure_one, args=(p,), daemon=True).start()
            with self.cond:
                if not vacant:
                    continue
                busy = {id(p) for p in self.seats if p is not None}
                spare = [p for p in self.peers.values() if p.alive and id(p) not in busy]
            for i in vacant:
                start, end = self.ranges[i]
                need = end - start
                same = [p for p in spare if p.dev and p.dev == self.seat_devs[i]
                        and (self._key(p) not in self.measured or self._max_layers(p) >= need)]
                pick = same[0] if same else None
                waited = time.time() - self.vacant_since.get(i, time.time())
                if pick is None and waited >= min(5.0, self.grace):
                    # another device that can hold these layers (prefer the fastest)
                    self._measure(spare)
                    fits = [p for p in spare if p.alive and self._key(p) in self.measured
                            and self._max_layers(p) >= need and self._may_carry(p)]
                    fits.sort(key=lambda p: self.measured[self._key(p)]["ms_per_layer"])
                    pick = fits[0] if fits else None
                if pick is not None:
                    spare.remove(pick)
                    self._fill(i, pick)
                elif waited >= self.grace:
                    self.status = (f"{self.seat_names[i]} did not come back and no other "
                                   f"device can take layers {start}-{end}")
                    return

    def _fill(self, index: int, peer) -> None:
        self.filling.add(index)
        self.filling_peer[index] = peer

        def run():
            span = self.ranges[index]
            try:
                self._load(peer, span)
            except Exception as exc:  # noqa: BLE001
                log("seat_fill_failed", seat=self.seat_names[index], worker=peer.name,
                    error=f"{type(exc).__name__}: {exc}")
                if peer.alive:
                    peer._lost(f"load failed: {exc}")
            else:
                peer.layers = span
                with self.cond:
                    self.seats[index] = peer
                    self.seat_devs[index] = peer.dev
                    self.vacant_since.pop(index, None)
                    stages = self.pipeline.stages
                    stages[index] = peer
                    self.cond.notify_all()
                log("seat_filled", seat=self.seat_names[index], worker=peer.name,
                    layers=list(span))
            finally:
                self.filling.discard(index)
                self.filling_peer.pop(index, None)
                with self.cond:
                    self.cond.notify_all()

        threading.Thread(target=run, daemon=True).start()

    # -- status --------------------------------------------------------------

    def summary(self) -> dict:
        with self.lock:
            seats = {id(p): i for i, p in enumerate(self.seats) if p is not None}
            sseats = {id(p): i for i, p in enumerate(self.scout_seats) if p is not None}
            devices = []
            for p in sorted(self.peers.values(), key=lambda p: p.name):
                m = self.measured.get(self._key(p), {})
                i = seats.get(id(p))
                j = sseats.get(id(p))
                devices.append({"name": p.name, "kind": m.get("kind"),
                                "layers": list(self.ranges[i]) if i is not None else
                                          list(self.scout_ranges[j]) if j is not None else None,
                                "pool": ("crew+scout" if i is not None and j is not None else
                                         "crew" if i is not None else "scout" if j is not None else None),
                                "state": "serving" if (i is not None or j is not None) else "standby",
                                "no_layers": self._no_layers.get(p.name) or None,   # #180: why it carries none
                                "ms_per_layer": m.get("ms_per_layer"),
                                "round_trip_ms": m.get("round_trip_ms"),
                                "model": (m.get("ident") or {}).get("label"),
                                "memory_mb": (m.get("mem") or {}).get("tested_mb"),
                                "max_layers": self._max_layers(p) if m else None})
            for i, p in enumerate(self.seats):
                if p is None or not p.alive:
                    devices.append({"name": self.seat_names[i], "kind": None,
                                    "layers": list(self.ranges[i]), "state": "missing"})
            return {"status": self.status, "devices": devices,
                    "mac_layers": (self.cfg.layers - self.local_start)
                    if self.local_start is not None else None}
