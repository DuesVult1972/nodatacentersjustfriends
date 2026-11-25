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
        env = dict(os.environ, PYTHONPATH=str(ROOT), NODATACENTERSJUSTFRIENDS_LIMITS=str(self.limits))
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
    """A fast device whose page dies above 3 layers: the host learns its limit
    from the crash reports, then a restarted host respects it from the start."""
    r = Run("crash_learns", workers=3, mac_max=12)
    try:
        r.sim("fast", probe={"ms_per_layer": 2, "kind": "ios"}, mem_layers=3)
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
        r2.sim("fast", probe={"ms_per_layer": 2, "kind": "ios"}, mem_layers=3)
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
        honest = [e for e in r.events() if e.get("event") == "math_check" and e.get("ok")]
        assert {e["name"] for e in honest} >= {"a", "b"} - {bad["name"]} or honest, "no honest device passed"
        before = r.count("chat_ready")
        r.wait("chat_ready", timeout=180, after=before)          # the chain without it
        assert "liar" not in _chain_names(r), "the liar is still in the chain"
        r.check_answers(ref)
        print(f"    caught the liar; honest checks passed: "
              f"{sorted({e['name'] for e in honest})}")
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
    sys.exit(main(sys.argv[1:]))
