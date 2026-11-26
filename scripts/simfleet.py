#!/usr/bin/env python3
"""Fleet scenarios with simulated devices: no phones needed.

    PYTHONPATH=. .venv/bin/python scripts/simfleet.py [scenario ...]

Each scenario starts a fresh host (Qwen3-0.6B, --plan auto) and a few simulated
devices (scripts/simdevice.mjs: the real page code with injected faults), then
checks that the host gets to a working chain on its own and that every answer
is identical to this Mac running the model alone.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "models/Qwen3-0.6B"
PORT = 8790
HOST = f"http://127.0.0.1:{PORT}"
WORK = Path("/tmp/qm-sim")
PROMPTS = ["What is the capital of France? Answer in one sentence.",
           "Count from one to five in words.",
           "Name three colours of the rainbow."]
MAX_TOKENS = 24
IOS = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Safari/604.1"


def reference() -> dict:
    cache = WORK / "reference.json"
    key = json.dumps([MODEL, PROMPTS, MAX_TOKENS])
    if cache.exists():
        data = json.loads(cache.read_text())
        if data.get("key") == key:
            return data["answers"]
    import torch

    from mesh.coordinator import Coordinator
    from mesh.gpucheck import dequantized_blocks
    from mesh.host import HostPipeline, LocalStage
    from mesh.qwen3 import BlockRunner, load_config

    cfg, _ = load_config(MODEL)
    runner = BlockRunner(cfg, dequantized_blocks(MODEL, 0, cfg.layers), 0, device="cpu")
    coord = Coordinator(MODEL, HostPipeline([LocalStage(runner, (0, cfg.layers))], cfg),
                        device="cpu", dtype=torch.float32)
    answers = {p: coord.generate(p, max_tokens=MAX_TOKENS, temperature=0.0).text.strip()
               for p in PROMPTS}
    WORK.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"key": key, "answers": answers}))
    return answers


class Run:
    def __init__(self, name: str, *, workers: int, mac_max: int, grace: float = 6,
                 load_idle: float = 10, budgets=(), limits: Path | None = None, extra=()):
        self.name = name
        self.dir = WORK / name
        if limits is None:
            shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.limits = limits or (self.dir / "limits.json")
        self.log_path = self.dir / f"host-{int(time.time())}.log"
        args = [sys.executable, "-u", "-m", "mesh.cli", "host", "--model", MODEL,
                "--plan", "auto", "--token", "nodatacentersjustfriends", "--port", str(PORT),
                "--workers", str(workers), "--mac-max-layers", str(mac_max),
                "--grace", str(grace), "--settle", "2", "--load-idle", str(load_idle), *extra]
        for b in budgets:
            args += ["--budget", b]
        # memory tests stop at 160 MB per simulated device (each test really allocates)
        env = dict(os.environ, PYTHONPATH=str(ROOT), NODATACENTERSJUSTFRIENDS_LIMITS=str(self.limits),
                   NODATACENTERSJUSTFRIENDS_SPIKE_MAX_MB="160",
                   NODATACENTERSJUSTFRIENDS_ICE="")      # one machine: no STUN needed
        self.host = subprocess.Popen(args, cwd=ROOT, env=env, stdout=open(self.log_path, "w"),
                                     stderr=subprocess.STDOUT)
        self.sims: dict[str, subprocess.Popen] = {}
        self._wait_http()

    def _wait_http(self) -> None:
        for _ in range(100):
            try:
                urllib.request.urlopen(HOST + "/status", timeout=1)
                return
            except OSError:
                time.sleep(0.3)
        raise RuntimeError("host did not start")

    def sim(self, name: str, **profile) -> None:
        profile = {"name": name, "ua": IOS, "dir": str(self.dir / name), **profile}
        out = open(self.dir / f"sim-{name}.log", "a")
        self.sims[name] = subprocess.Popen(["node", "scripts/simdevice.mjs", HOST,
                                            json.dumps(profile)], cwd=ROOT, stdout=out,
                                           stderr=subprocess.STDOUT)

    def kill_sim(self, name: str) -> None:
        proc = self.sims.pop(name)
        proc.kill()
        proc.wait()

    def events(self) -> list[dict]:
        out = []
        text = self.log_path.read_text().replace("}{\"event\"", "}\n{\"event\"")
        for line in text.splitlines():
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def count(self, event: str) -> int:
        return sum(1 for e in self.events() if e.get("event") == event)

    def wait(self, event: str, timeout: float = 120, after: int = 0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            hits = [e for e in self.events() if e.get("event") == event]
            if len(hits) > after:
                return hits[after]
            if self.host.poll() is not None:
                raise AssertionError(f"host exited waiting for {event}")
            time.sleep(0.3)
        raise AssertionError(f"timed out waiting for {event} (#{after + 1})")

    def ask(self, prompt: str, max_tokens: int = MAX_TOKENS, wan_ms: float = 0.0) -> str:
        req = urllib.request.Request(HOST + "/chat", method="POST",
                                     data=json.dumps({"prompt": prompt, "max_tokens": max_tokens,
                                                      "wan_ms": wan_ms}).encode())
        return urllib.request.urlopen(req, timeout=600).read().decode().strip()

    def check_answers(self, ref: dict) -> None:
        for p in PROMPTS:
            got = self.ask(p)
            if got != ref[p]:
                raise AssertionError(f"answer differs for {p!r}:\n  got {got!r}\n  ref {ref[p]!r}")

    def stop(self) -> None:
        # host first: devices killed by the test's own shutdown must not be learned
        # as devices that died after loading (11-25: it wrote strikes into limits.json)
        self.host.send_signal(signal.SIGINT)
        try:
            self.host.wait(10)
        except subprocess.TimeoutExpired:
            self.host.kill()
        for name in list(self.sims):
            self.kill_sim(name)
        subprocess.run(["pkill", "-f", f"simdevice.mjs {HOST}"], check=False)
        # simulated devices' saved slices: hundreds of MB per scenario; keep the
        # logs and the device ids/limits, drop the slices
        for cache in self.dir.glob("*/cache"):
            shutil.rmtree(cache, ignore_errors=True)


# ---------------------------------------------------------------------------

def s_basic(ref):
    """4 devices (one slow CPU-only), no faults: plan, load, 3 identical answers."""
    r = Run("basic", workers=3, mac_max=12)
    try:
        for n, ms in (("a", 10), ("b", 12), ("c", 14)):
            r.sim(n, probe={"ms_per_layer": ms, "kind": "ios"})
        r.sim("slow", probe={"ms_per_layer": 90, "kind": "ios-cpu"}, slow_ms=5)
        r.wait("chat_ready")
        r.check_answers(ref)
    finally:
        r.stop()


def s_crash_learns(ref):
    """A fast device whose page dies above 3 layers although its memory test passed:
    the host learns its limit from the crash reports, then a restarted host respects
    it from the start."""
    r = Run("crash_learns", workers=3, mac_max=12)
    try:
        r.sim("fast", probe={"ms_per_layer": 2, "kind": "ios"}, mem_layers=3, spike_blind=True)
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("c", probe={"ms_per_layer": 10, "kind": "ios"})
        r.wait("chat_ready", timeout=240)
        crashes = r.count("device_crashed_loading")
        assert crashes >= 1, "no crash was reported"
        r.check_answers(ref)
        print(f"    learned after {crashes} crash report(s)")
    finally:
        r.stop()
    r2 = Run("crash_learns", workers=3, mac_max=12, limits=r.limits)
    try:
        r2.sim("fast", probe={"ms_per_layer": 2, "kind": "ios"}, mem_layers=3, spike_blind=True)
        r2.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r2.sim("c", probe={"ms_per_layer": 10, "kind": "ios"})
        r2.wait("chat_ready", timeout=120)
        assert r2.count("device_crashed_loading") == 0, "crashed again after a restart"
    finally:
        r2.stop()


def s_drop_during_load(ref):
    """A network drop mid-load: the device comes back and is loaded again; it is
    NOT treated as a memory crash."""
    r = Run("drop_during_load", workers=3, mac_max=12)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("b", probe={"ms_per_layer": 5, "kind": "ios"}, drop_load=1)   # fastest: gets layers
        r.sim("c", probe={"ms_per_layer": 10, "kind": "ios"})
        r.wait("chat_ready", timeout=180)
        assert r.count("device_crashed_loading") == 0, "a drop was counted as a crash"
        r.check_answers(ref)
    finally:
        r.stop()


def s_freeze_during_load(ref):
    """A page that freezes mid-load (socket open, no frames): dropped after
    --load-idle, and the host goes on without it."""
    r = Run("freeze_during_load", workers=2, mac_max=12, load_idle=6)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("frozen", probe={"ms_per_layer": 9, "kind": "ios"}, freeze_load=1)
        r.wait("chat_ready", timeout=180)
        r.check_answers(ref)
    finally:
        r.stop()


def s_standby_takes_seat(ref):
    """A serving device leaves for good; a standby that fits takes its seat
    (no full re-plan)."""
    r = Run("standby_takes_seat", workers=2, mac_max=16, budgets=["ios=100"])
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"}, leave_after=4)
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r.wait("chat_ready")
        r.sim("spare", probe={"ms_per_layer": 50, "kind": "ios"})
        r.wait("seat_filled", timeout=60)
        assert r.count("replanning") == 0, "re-planned instead of using the standby"
        r.check_answers(ref)
    finally:
        r.stop()


def s_leave_replans(ref):
    """A serving device leaves and no standby exists: after --grace the host
    re-plans with the devices that are left."""
    # a (fast, room for 9 layers) takes 9 of the 12 device layers; b and c hold
    # 6 each, so neither alone can take a's seat, but together they can hold 12
    r = Run("leave_replans", workers=3, mac_max=16, grace=5,
            budgets=["ios=150", "ios-webgl=100"])
    try:
        r.sim("a", probe={"ms_per_layer": 5, "kind": "ios"}, leave_after=3)
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios-webgl"})
        r.sim("c", probe={"ms_per_layer": 10, "kind": "ios-webgl"})
        r.wait("chat_ready")
        r.wait("replanning", timeout=60)
        r.wait("chat_ready", after=1, timeout=120)
        r.check_answers(ref)
    finally:
        r.stop()


def s_mid_answer_loss(ref):
    """A device is lost in the middle of an answer; a standby takes its seat and
    the answer finishes, identical to the reference."""
    r = Run("mid_answer_loss", workers=3, mac_max=16, budgets=["ios=100"])
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"}, slow_ms=15)
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"}, slow_ms=15)
        r.sim("c", probe={"ms_per_layer": 60, "kind": "ios"})
        r.wait("chat_ready")
        r.sim("spare", probe={"ms_per_layer": 30, "kind": "ios"})
        time.sleep(4)                      # let the spare connect and be measured
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("text", r.ask(PROMPTS[1])))
        t.start()
        time.sleep(2.5)
        serving = [e["name"] for e in r.events() if e.get("event") == "worker_hello"]
        victim = next(n for n in ("a", "b") if n in serving)
        r.kill_sim(victim)
        t.join(300)
        assert result.get("text") == ref[PROMPTS[1]], f"answer differs: {result.get('text')!r}"
        assert r.count("recovered") >= 1, "no recovery recorded"
    finally:
        r.stop()


def s_waits_for_more(ref):
    """Too little memory connected: the host waits (says how short it is) and
    starts by itself once more devices join."""
    r = Run("waits_for_more", workers=2, mac_max=20, budgets=["ios=40"])
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r.wait("plan_waiting", timeout=90)
        r.sim("c", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("d", probe={"ms_per_layer": 10, "kind": "ios"})
        r.wait("chat_ready", timeout=180)
        r.check_answers(ref)
    finally:
        r.stop()


WEAK = ("iphone-old", "iphone-old2", "ipad")     # 1-layer devices: under the minimum share


def _tonight_devices(r, drop=True):
    for n in ("iphone", "iphone-2", "iphone-3"):
        r.sim(n, probe={"ms_per_layer": 14, "kind": "ios"}, mem_layers=2)
    r.sim("iphone-old", probe={"ms_per_layer": 33, "kind": "ios-webgl"}, mem_layers=1,
          **({"drop_load": 2} if drop else {}))              # its screen slept once
    r.sim("iphone-old2", probe={"ms_per_layer": 38, "kind": "ios-webgl"}, mem_layers=1)
    r.sim("ipad", probe={"ms_per_layer": 52, "kind": "ios-webgl"}, mem_layers=1)
    r.sim("mac", ua="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari/605.1",
          probe={"ms_per_layer": 50, "kind": "desktop-webgl"}, mem_layers=3)


def _chain_names(r) -> set:
    last = [e for e in r.events() if e.get("event") == "chat_ready"][-1]
    return {s["name"] for s in last["stages"]}


def s_tonight(ref):
    """Replay of 2026-11-16's 8B evening: 7 devices like Butch's, every memory
    limit unknown at the start. Decision #180: the three 1-layer devices end up
    carrying nothing (they stay connected); the chain is the rest; no help needed."""
    # 0.6B stand-ins for the real limits: WebGPU iPhones die above 2 layers,
    # WebGL ones above 1, the Mac mini above 3 (Intel graphics memory). The host
    # starts with default budgets (25 layers) and must learn all of it. 3 x 2 + 3
    # + the host's 19 = 28: the strong devices alone hold the model.
    r = Run("tonight", workers=6, mac_max=19, grace=8)
    try:
        _tonight_devices(r)
        begin = time.time()
        r.wait("chat_ready", timeout=420)
        crashes = r.count("device_crashed_loading")
        print(f"    working chain after {time.time() - begin:.0f} s, {crashes} crash report(s), "
              f"{r.count('plan')} plan(s)")
        r.check_answers(ref)
        chain = _chain_names(r)
        assert not chain & set(WEAK), f"weak devices carry layers: {sorted(chain & set(WEAK))}"
        print(f"    chain: {sorted(chain)}; no layers: {sorted({e['name'] for e in r.events() if e.get('event') == 'device_no_layers'})}")
    finally:
        r.stop()
    r2 = Run("tonight", workers=6, mac_max=19, grace=8, limits=r.limits)
    try:
        _tonight_devices(r2, drop=False)
        begin = time.time()
        r2.wait("chat_ready", timeout=240)
        print(f"    next evening: working chain after {time.time() - begin:.0f} s, "
              f"{r2.count('device_crashed_loading')} crash(es)")
        assert r2.count("device_crashed_loading") == 0, "crashed again on the next evening"
        assert not _chain_names(r2) & set(WEAK), "weak devices carry layers on the next evening"
        r2.check_answers(ref)
    finally:
        r2.stop()


def s_silent_connection(ref):
    """A serving device's connection goes silent with no error on the phone (the
    11-17 Wi-Fi blip): its page notices within 45 s and rejoins by itself."""
    r = Run("silent_connection", workers=2, mac_max=16, budgets=["ios=100"], grace=90)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"}, deaf_after=2)
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r.wait("chat_ready")
        joins = r.count("worker_connected")
        deadline = time.time() + 90
        while time.time() < deadline and r.count("worker_connected") <= joins:
            time.sleep(1)
        assert r.count("worker_connected") > joins, "the silent device never rejoined"
        r.wait("seat_filled", timeout=60)
        r.check_answers(ref)
    finally:
        r.stop()


def s_slow_replacement(ref):
    """A device is lost mid-answer and the only standby takes 30 s to load (longer than
    grace + load idle): the answer keeps waiting while the load makes progress and
    finishes identical to the reference (DEVICE_RULES gap 4)."""
    r = Run("slow_replacement", workers=3, mac_max=16, budgets=["ios=100"], grace=6, load_idle=10)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"}, slow_ms=15)
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"}, slow_ms=15)
        r.sim("c", probe={"ms_per_layer": 60, "kind": "ios"})
        r.wait("chat_ready")
        r.sim("spare", probe={"ms_per_layer": 30, "kind": "ios"}, slow_load_s=30)
        time.sleep(4)
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("text", r.ask(PROMPTS[1])))
        t.start()
        time.sleep(2.5)
        serving = [e["name"] for e in r.events() if e.get("event") == "worker_hello"]
        victim = next(n for n in ("a", "b") if n in serving)
        r.kill_sim(victim)
        t.join(300)
        assert result.get("text") == ref[PROMPTS[1]], f"answer differs: {result.get('text')!r}"
        waits = [e.get("seconds", 0) for e in r.events() if e.get("event") == "recovered"]
        assert waits and max(waits) > 16, f"no long recovery recorded: {waits}"
        print(f"    answer waited {max(waits):.0f} s for the slow replacement")
    finally:
        r.stop()


def s_lying_device(ref):
    """A device whose math is wrong (bad driver or dishonest) is caught by the load
    check, dropped and kept out of the chain; answers stay identical (gap 3)."""
    r = Run("lying_device", workers=3, mac_max=16, budgets=["ios=100"], grace=6)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("liar", probe={"ms_per_layer": 8, "kind": "ios"}, corrupt=True)   # fastest: always seated
        bad = r.wait("device_failed_math", timeout=180)
        assert bad["name"] == "liar", f"the wrong device failed: {bad}"
        # the chain without it (a chain published the moment it was dropped heals
        # through its empty seat: grace, then a re-plan)
        deadline = time.time() + 180
        while "liar" in _chain_names(r) if r.count("chat_ready") else True:
            assert time.time() < deadline, "the liar is still in the chain"
            time.sleep(0.5)
        r.check_answers(ref)
        deadline = time.time() + 120
        honest = []
        while not honest:
            assert time.time() < deadline, "no honest device passed its check"
            honest = [e for e in r.events() if e.get("event") == "math_check" and e.get("ok")]
            time.sleep(0.5)
        print(f"    caught the liar; honest checks passed: "
              f"{sorted({e['name'] for e in honest})}")
    finally:
        r.stop()


def s_spike_decides(ref):
    """Decision #180 decided by the memory test (spike) seconds after a device joins:
    weak devices never get a load, so nothing has to load and fail first. A weak
    device joining a running crew is decided the same way."""
    r = Run("spike_decides", workers=3, mac_max=16)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"}, mem_layers=8)
        r.sim("b", probe={"ms_per_layer": 12, "kind": "ios"}, mem_layers=8)
        for n in ("old1", "old2"):
            r.sim(n, probe={"ms_per_layer": 30, "kind": "ios-webgl"}, mem_layers=1)
        r.wait("chat_ready", timeout=180)
        r.sim("late", probe={"ms_per_layer": 33, "kind": "ios-webgl"}, mem_layers=1)
        r.wait("device_weak", timeout=60, after=2)
        joined = {e["name"]: e for e in r.events() if e.get("event") == "worker_connected"}
        weak = {e["name"]: e for e in r.events() if e.get("event") == "device_weak"}
        assert set(weak) == {"old1", "old2", "late"}, f"weak devices: {sorted(weak)}"
        slow = {n: e["seconds_since_join"] for n, e in weak.items() if e["seconds_since_join"] > 20}
        assert not slow, f"decided too late: {slow}"
        for n in weak:
            text = (r.dir / f"sim-{n}.log").read_text()
            assert "load #" not in text, f"{n} was handed layers"
        assert r.count("device_crashed_loading") == 0, "a load crashed"
        r.check_answers(ref)
        print("    weak devices decided " + ", ".join(f"{n} in {e['seconds_since_join']} s"
                                              for n, e in sorted(weak.items())) + "; none loaded layers")
    finally:
        r.stop()


def s_helper_checks(ref):
    """Weak devices check the crew's math one layer at a time from their own copies
    (#180), on inputs a cheater can't recognise. Agreement = no host work; a
    disagreement makes the host compute and ban whoever is wrong: here a lying
    device AND a lying helper."""
    r = Run("helper_checks", workers=3, mac_max=16, budgets=["ios=100"], grace=6)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("b", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("liar", probe={"ms_per_layer": 8, "kind": "ios"}, corrupt=True)     # always seated
        r.sim("helper", probe={"ms_per_layer": 30, "kind": "ios-webgl"}, mem_layers=1)
        r.sim("badhelper", probe={"ms_per_layer": 25, "kind": "ios-webgl"}, mem_layers=1, corrupt=True)
        deadline = time.time() + 240
        def banned():
            return {e["name"] for e in r.events() if e.get("event") == "device_failed_math"}
        while not {"liar", "badhelper"} <= banned():
            assert time.time() < deadline, f"not caught in time; banned: {sorted(banned())}"
            time.sleep(1)
        assert "helper" not in banned() and not banned() & {"a", "b"}, f"an honest device was banned: {sorted(banned())}"
        by_helper = [e for e in r.events() if e.get("event") == "math_check" and e.get("by") == "helper" and e.get("ok")]
        deadline = time.time() + 120
        while not by_helper:
            assert time.time() < deadline, "no check was settled by a helper alone"
            time.sleep(1)
            by_helper = [e for e in r.events() if e.get("event") == "math_check" and e.get("by") == "helper" and e.get("ok")]
        r.check_answers(ref)
        host_checks = sum(1 for e in r.events() if e.get("event") == "math_check" and e.get("by") == "host")
        print(f"    helper settled {len(by_helper)} check(s) alone; host computed {host_checks}; "
              f"banned: {sorted(banned())}")
    finally:
        r.stop()


def _host_bytes(r, after_line: int = 0) -> int:
    return sum(e.get("bytes", 0) for e in r.events()[after_line:] if e.get("event") == "shard_served")


def s_seeding(ref):
    """Two weak helpers keep the crew's layer pieces (#180). A replacement device that
    has never seen the model loads its whole slice from them over WebRTC: zero bytes
    from the host. Answers identical."""
    r = Run("seeding", workers=2, mac_max=16, budgets=["ios=100"], grace=6)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("b", probe={"ms_per_layer": 11, "kind": "ios"})
        for n in ("h1", "h2"):
            r.sim(n, probe={"ms_per_layer": 30, "kind": "ios-webgl"}, mem_layers=1)
        r.wait("chat_ready", timeout=180)
        # both helpers keep every piece; the host uploads each piece once to helpers
        def holds():
            out = {}
            for e in r.events():
                if e.get("event") == "seeded":
                    out[e["name"]] = set(e.get("holds") or [])
            return out
        deadline = time.time() + 150
        while not (len(holds()) == 2 and all(h >= set(range(12)) for h in holds().values())):
            assert time.time() < deadline, f"helpers did not get 2 copies: {holds()}"
            time.sleep(1)
        first = _host_bytes(r)
        hello_bytes = sum((e.get("source") or {}).get("host", 0) for e in r.events() if e.get("event") == "worker_hello")
        to_helpers = first - hello_bytes
        assert to_helpers <= 12 * 16.0e6, f"the host uploaded {to_helpers / 1e6:.0f} MB to helpers (12 pieces = 190 MB)"
        r.sim("c", probe={"ms_per_layer": 12, "kind": "ios"})   # fresh: no saved layers
        time.sleep(6)
        mark = len(r.events())
        serving = [e["name"] for e in r.events() if e.get("event") == "worker_hello"]
        victim = next(n for n in ("a", "b") if n in serving)
        r.kill_sim(victim)
        hello = None
        deadline = time.time() + 120
        while hello is None:
            assert time.time() < deadline, "the replacement never loaded"
            hello = next((e for e in r.events()[mark:] if e.get("event") == "worker_hello" and e.get("name") == "c"), None)
            time.sleep(0.5)
        src = hello.get("source") or {}
        host_after = _host_bytes(r, mark)
        assert src.get("seeds", 0) > 0, f"nothing came from helpers: {src}"
        assert src.get("host", 0) == 0 and host_after == 0, f"the host still uploaded: {src}, {host_after} bytes"
        r.check_answers(ref)
        print(f"    first load: {hello_bytes / 1e6:.0f} MB to devices + {to_helpers / 1e6:.0f} MB to helpers "
              f"(second copies helper to helper); replacement: "
              f"{src['seeds'] / 1e6:.0f} MB from helpers, 0 from the host")
    finally:
        r.stop()


def s_bad_seed(ref):
    """The only helper's copy is corrupt: the replacement's checksum catches every
    piece and it falls back to the host's own download. Answers identical."""
    r = Run("bad_seed", workers=2, mac_max=16, budgets=["ios=100"], grace=6)
    try:
        r.sim("a", probe={"ms_per_layer": 10, "kind": "ios"})
        r.sim("b", probe={"ms_per_layer": 11, "kind": "ios"})
        r.sim("bad", probe={"ms_per_layer": 30, "kind": "ios-webgl"}, mem_layers=1, corrupt_seed=True)
        r.wait("chat_ready", timeout=180)
        r.wait("seeded", timeout=120)
        r.sim("c", probe={"ms_per_layer": 12, "kind": "ios"})
        time.sleep(6)
        mark = len(r.events())
        serving = [e["name"] for e in r.events() if e.get("event") == "worker_hello"]
        r.kill_sim(next(n for n in ("a", "b") if n in serving))
        hello = None
        deadline = time.time() + 120
        while hello is None:
            assert time.time() < deadline, "the replacement never loaded"
            hello = next((e for e in r.events()[mark:] if e.get("event") == "worker_hello" and e.get("name") == "c"), None)
            time.sleep(0.5)
        src = hello.get("source") or {}
        assert src.get("seeds", 0) == 0 and src.get("host", 0) > 0, f"bad copies got through? {src}"
        r.check_answers(ref)
        print(f"    every bad piece caught; {src['host'] / 1e6:.0f} MB from the host instead")
    finally:
        r.stop()


def s_pooled_235b_shape(ref):
    """The 235B's shape at small scale: the host keeps only 4 of 28 layers, so 8 slow
    devices on internet delay (+50 ms each way per hop) carry the rest, 3 layers each,
    with one spare. Two weak phones stay out (#180). A device dies mid-answer (the
    spare takes its seat), then another leaves for good (re-plan); every answer
    stays identical to the reference."""
    WAN_MS = 50.0
    r = Run("pooled_235b_shape", workers=8, mac_max=4, budgets=["ios=52"], grace=6)
    try:
        for i in range(8):
            r.sim(f"d{i}", probe={"ms_per_layer": 12 + 2 * (i % 4), "kind": "ios"})
        for n in ("weak1", "weak2"):                            # 1 layer each: no seat
            r.sim(n, probe={"ms_per_layer": 30, "kind": "ios-webgl"}, mem_layers=1)
        r.wait("chat_ready", timeout=300)
        chain = _chain_names(r) - {"mac"}
        assert len(chain) >= 8, f"expected 8 devices in the chain, got {sorted(chain)}"
        assert not chain & {"weak1", "weak2"}, "weak devices carry layers"
        t0 = time.time()
        for p in PROMPTS:
            got = r.ask(p, wan_ms=WAN_MS)
            assert got == ref[p], f"answer differs on internet delay: {got!r}"
        rate = len(PROMPTS) * MAX_TOKENS / (time.time() - t0)
        print(f"    {len(chain)} devices + host, +{WAN_MS:.0f} ms each way: ~{rate:.1f} tokens/s")
        r.sim("spare", probe={"ms_per_layer": 14, "kind": "ios"})
        time.sleep(5)
        result = {}
        th = threading.Thread(target=lambda: result.setdefault("t", r.ask(PROMPTS[1], wan_ms=WAN_MS)))
        th.start()
        time.sleep(3)
        r.kill_sim(sorted(chain)[2])                             # dies mid-answer
        th.join(600)
        assert result.get("t") == ref[PROMPTS[1]], f"mid-answer drop: {result.get('t')!r}"
        r.sim("spare2", probe={"ms_per_layer": 16, "kind": "ios"})   # 7 x 3 + 4 < 28: needs a standby
        time.sleep(5)
        r.kill_sim(sorted(chain)[5])                             # leaves for good
        got = r.ask(PROMPTS[0], wan_ms=WAN_MS)
        assert got == ref[PROMPTS[0]], f"after a device left: {got!r}"
        print(f"    mid-answer drop and a device leaving: answers identical; "
              f"{r.count('recovered')} recovery(ies), {r.count('replanning')} re-plan(s)")
    finally:
        r.stop()


def s_concurrent(ref):
    """Throughput mode: 1, 2 and 4 chats in the chain at once. Every answer must
    match the one-at-a-time reference; total words/s should rise with chats."""
    from concurrent.futures import ThreadPoolExecutor

    # balanced chain (a chain runs no faster than its slowest station): 3
    # devices of ~6 layers each, the Mac 10
    r = Run("concurrent", workers=3, mac_max=10, budgets=("ios=110",))
    try:
        for n in ("a", "b", "c"):
            r.sim(n, probe={"ms_per_layer": 12, "kind": "ios"}, slow_ms=8)
        r.wait("chat_ready")
        prompts = (PROMPTS * 4)
        rates = {}
        for k in (1, 2, 4):
            batch = prompts[:k]
            t0 = time.time()
            with ThreadPoolExecutor(k) as pool:
                got = list(pool.map(r.ask, batch))
            wall = time.time() - t0
            for p, g in zip(batch, got):
                if g != ref[p]:
                    raise AssertionError(f"{k} at once: answer differs for {p!r}:\n  got {g!r}\n  ref {ref[p]!r}")
            rates[k] = len(batch) * MAX_TOKENS / wall
            print(f"    {k} at once: {wall:.1f} s, ~{rates[k]:.1f} tokens/s total")
        if rates[4] < rates[1] * 1.5:
            raise AssertionError(f"no throughput gain: {rates}")
    finally:
        r.stop()


# -- host switch (Decision #184) ------------------------------------------------
# A stand-in tunnel (scripts/simfront.py) owns the public port; host A and the
# standby's host B run on their own ports with their own record folders, like two
# machines. Devices only ever know the public port.
PORT_A, PORT_B = PORT + 1, PORT + 2
SWITCH_ENV = {"NODATACENTERSJUSTFRIENDS_HOST_KEY": "simkey", "NODATACENTERSJUSTFRIENDS_SPIKE_MAX_MB": "160",
              "NODATACENTERSJUSTFRIENDS_ICE": "", "NODATACENTERSJUSTFRIENDS_POLL_S": "1",
              "NODATACENTERSJUSTFRIENDS_SILENT_S": "8", "NODATACENTERSJUSTFRIENDS_DRAIN_S": "60"}


def _machine_env(d: Path, extra=None) -> dict:
    (d / "run").mkdir(parents=True, exist_ok=True)
    return dict(os.environ, PYTHONPATH=str(ROOT), **SWITCH_ENV,
                NODATACENTERSJUSTFRIENDS_LIMITS=str(d / "limits.json"),
                NODATACENTERSJUSTFRIENDS_SIGNATURES=str(d / "signatures.jsonl"),
                NODATACENTERSJUSTFRIENDS_RUN_DIR=str(d / "run"), **(extra or {}))


def _host_args(port: int, workers: int, mac_max: int) -> list:
    return [sys.executable, "-u", "-m", "mesh.cli", "host", "--model", MODEL, "--plan", "auto",
            "--token", "nodatacentersjustfriends", "--port", str(port), "--workers", str(workers),
            "--mac-max-layers", str(mac_max), "--grace", "6", "--settle", "2", "--load-idle", "10"]


class _Pid:
    """A process another process started (host B, started by the standby)."""
    def __init__(self, pid: int):
        self.pid = pid

    def poll(self):
        try:
            os.kill(self.pid, 0)
            return None
        except OSError:
            return 1

    def send_signal(self, sig):
        try:
            os.kill(self.pid, sig)
        except OSError:
            pass

    def kill(self):
        self.send_signal(signal.SIGKILL)

    def wait(self, timeout=None):
        end = time.time() + (timeout or 30)
        while self.poll() is None and time.time() < end:
            time.sleep(0.2)
        if self.poll() is None:
            raise subprocess.TimeoutExpired("host", timeout)


def start_b(d: Path) -> int:
    """The standby's start command in the simulator: host B on its own port, then the
    stand-in tunnel serves it (the real one: host.sh start runs the connector)."""
    cfg = json.loads((d / "b.json").read_text())
    log = d / "B" / f"host-{int(time.time())}.log"
    proc = subprocess.Popen(_host_args(PORT_B, cfg["workers"], cfg["mac_max"]), cwd=ROOT,
                            env=_machine_env(d / "B", cfg.get("env")), stdout=open(log, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    (d / "b.pid").write_text(f"{proc.pid}\n{log}")
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT_B}/status", timeout=1)
            break
        except OSError:
            time.sleep(0.3)
    (d / "front").write_text(f"{PORT_B} {proc.pid}")
    return 0


class SwitchRun(Run):
    def __init__(self, name: str, *, workers: int = 2, mac_max: int = 12, b_env=None):
        self.name, self.dir = name, WORK / name
        shutil.rmtree(self.dir, ignore_errors=True)
        for m in ("A", "B"):
            (self.dir / m / "run").mkdir(parents=True, exist_ok=True)
        (self.dir / "A" / "run" / "invite_token").write_text("nodatacentersjustfriends")
        (self.dir / "b.json").write_text(json.dumps({"workers": workers, "mac_max": mac_max, "env": b_env or {}}))
        self.front = subprocess.Popen([sys.executable, "scripts/simfront.py", str(PORT), str(self.dir / "front")],
                                      cwd=ROOT, stdout=open(self.dir / "front.log", "w"), stderr=subprocess.STDOUT)
        self.log_a = self.dir / "A" / f"host-{int(time.time())}.log"
        self.a = subprocess.Popen(_host_args(PORT_A, workers, mac_max), cwd=ROOT, env=_machine_env(self.dir / "A"),
                                  stdout=open(self.log_a, "w"), stderr=subprocess.STDOUT)
        (self.dir / "front").write_text(f"{PORT_A} {self.a.pid}")
        self.host, self.log_path = self.a, self.log_a
        self.b = None
        self.standby = None
        self.sims = {}
        self._wait_http()

    def start_standby(self):
        cmd = f"{sys.executable} scripts/simfleet.py --start-b {self.dir}"
        self.standby_log = self.dir / "standby.log"
        self.standby = subprocess.Popen(
            [sys.executable, "-u", "-m", "mesh.cli", "standby", "--url", HOST, "--token", "nodatacentersjustfriends",
             "--key", "simkey", "--front", str(self.dir / "front"), "--start", cmd],
            cwd=ROOT, env=_machine_env(self.dir / "B"), stdout=open(self.standby_log, "w"), stderr=subprocess.STDOUT)

    def standby_events(self) -> list:
        out = []
        for line in self.standby_log.read_text().splitlines() if self.standby_log.exists() else []:
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def wait_standby(self, event: str, timeout: float = 60) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            hit = [e for e in self.standby_events() if e.get("event") == event]
            if hit:
                return hit[0]
            time.sleep(0.3)
        raise AssertionError(f"standby: timed out waiting for {event}")

    def use_b(self, timeout: float = 90) -> None:
        end = time.time() + timeout
        while time.time() < end and not (self.dir / "b.pid").exists():
            time.sleep(0.3)
        if not (self.dir / "b.pid").exists():
            raise AssertionError("host B never started")
        pid, log = (self.dir / "b.pid").read_text().split("\n", 1)
        self.b = _Pid(int(pid))
        self.host, self.log_path = self.b, Path(log.strip())

    def use_a(self) -> None:
        self.host, self.log_path = self.a, self.log_a

    def stop(self) -> None:
        if self.b is None and (self.dir / "b.pid").exists():      # started but never used
            self.b = _Pid(int((self.dir / "b.pid").read_text().split()[0]))
        for p in (self.standby, self.a, self.b):
            if p is None:
                continue
            p.send_signal(signal.SIGCONT)
            p.send_signal(signal.SIGINT)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        for name in list(self.sims):
            self.kill_sim(name)
        subprocess.run(["pkill", "-f", f"simdevice.mjs {HOST}"], check=False)
        self.front.kill()
        for cache in self.dir.glob("*/cache"):
            shutil.rmtree(cache, ignore_errors=True)


def _switch_devices(r):
    for n, ms in (("a", 10), ("b", 12), ("c", 14)):
        r.sim(n, probe={"ms_per_layer": ms, "kind": "ios"})


def s_planned_handoff(ref):
    """Host switch: a planned handoff to a standby; devices keep their layers, records move."""
    r = SwitchRun("planned_handoff")
    try:
        _switch_devices(r)
        r.wait("chat_ready")
        r.check_answers(ref)
        r.start_standby()
        r.wait_standby("standby_records", 30)
        t0 = time.time()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT_A}/host/handoff", method="POST", data=b"{}")
        urllib.request.urlopen(req, timeout=10).read()
        r.wait("handed_off", 90)
        time.sleep(2)                               # the standby's next pull sees it
        r.wait_standby("standby_saw_handoff", 20)
        limits_a = (r.dir / "A" / "limits.json").read_text() if (r.dir / "A" / "limits.json").exists() else None
        r.a.send_signal(signal.SIGINT)              # host.sh handoff: stop host + connector
        r.a.wait(15)
        took = r.wait_standby("standby_takes_over", 60)
        assert took["why"] == "handed off", took
        r.use_b()
        r.wait("chat_ready", 180)
        r.check_answers(ref)
        served = sum(1 for e in r.events() if e.get("event") == "shard_served")
        assert served == 0, f"devices downloaded {served} pieces from the new host (should keep theirs)"
        if limits_a is not None:            # everything A learned is on B (B keeps learning after)
            a, b = json.loads(limits_a), json.loads((r.dir / "B" / "limits.json").read_text())
            for dev, per in a.items():
                for model, rec in per.items():
                    if isinstance(rec, dict) and "best" in rec:
                        assert b.get(dev, {}).get(model, {}).get("best") == rec["best"], f"limit for {dev} lost"
        print(f"    answers back {time.time() - t0:.0f} s after the handoff began; 0 pieces re-downloaded", flush=True)
    finally:
        r.stop()


def s_host_dies(ref):
    """Host switch: the host machine dies; the standby takes over and answers work."""
    r = SwitchRun("host_dies")
    try:
        _switch_devices(r)
        r.wait("chat_ready")
        r.start_standby()
        r.wait_standby("standby_records", 30)
        t0 = time.time()
        r.a.kill()                                   # power cut: no handoff, connector gone
        took = r.wait_standby("standby_takes_over", 60)
        assert "silent" in took["why"], took
        r.use_b()
        r.wait("chat_ready", 180)
        r.check_answers(ref)
        print(f"    answers back {time.time() - t0:.0f} s after the host died", flush=True)
    finally:
        r.stop()


def s_no_two_hosts(ref):
    """Host switch: a frozen host still holds its connector, so the standby must NOT take over."""
    r = SwitchRun("no_two_hosts")
    try:
        _switch_devices(r)
        r.wait("chat_ready")
        r.start_standby()
        r.wait_standby("standby_records", 30)
        r.a.send_signal(signal.SIGSTOP)              # frozen: silent, but its port (connector) is up
        time.sleep(40)
        assert not any(e.get("event") == "standby_takes_over" for e in r.standby_events()), "standby took over a live host"
        assert any(e.get("event") == "standby_waits" for e in r.standby_events()), "standby never noticed"
        assert not (r.dir / "b.pid").exists(), "a second host started"
        r.a.send_signal(signal.SIGCONT)
        r.check_answers(ref)                         # the old host carries on
    finally:
        r.stop()


def s_old_code_after_switch(ref):
    """Host switch: the new host runs newer code; every page reloads onto it and answers work."""
    r = SwitchRun("old_code_after_switch", b_env={"NODATACENTERSJUSTFRIENDS_CODE_SALT": "newer"})
    try:
        _switch_devices(r)
        r.wait("chat_ready")
        r.start_standby()
        r.wait_standby("standby_records", 30)
        req = urllib.request.Request(f"http://127.0.0.1:{PORT_A}/host/handoff", method="POST", data=b"{}")
        urllib.request.urlopen(req, timeout=10).read()
        r.wait("handed_off", 90)
        time.sleep(2)
        r.a.send_signal(signal.SIGINT)
        r.a.wait(15)
        r.wait_standby("standby_takes_over", 60)
        r.use_b()
        r.wait("chat_ready", 180)
        r.check_answers(ref)
        reloads = sum(open(f).read().count('"reload"') for f in r.dir.glob("sim-*.log"))
        print(f"    page reloads seen: {reloads}", flush=True)
    finally:
        r.stop()


SCENARIOS = {name[2:]: fn for name, fn in list(globals().items()) if name.startswith("s_")}


def main(argv) -> int:
    names = argv or list(SCENARIOS)
    print("computing the Mac-alone reference answers…", flush=True)
    ref = reference()
    results = {}
    for name in names:
        print(f"--- {name}: {SCENARIOS[name].__doc__.split(chr(10))[0]}", flush=True)
        begin = time.time()
        try:
            SCENARIOS[name](ref)
            results[name] = "PASS"
        except Exception as exc:  # noqa: BLE001
            results[name] = f"FAIL: {exc}"
        print(f"    {results[name]} ({time.time() - begin:.0f} s)", flush=True)
    print(json.dumps(results, indent=1))
    return 0 if all(v == "PASS" for v in results.values()) else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--start-b"]:
        sys.exit(start_b(Path(sys.argv[2])))
    sys.exit(main(sys.argv[1:]))
