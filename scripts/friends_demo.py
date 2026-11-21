"""Friends pages with DEMO data: no model, no devices, nothing loaded (2026-11-20).

    python3 scripts/friends_demo.py [--port 8790]

Serves the real pages and the real job board over fake backends: the "models"
type canned words slowly and the device list is made up. Every page shows a
DEMO DATA banner (state.demo = True). For looking at the UI only.
"""
import argparse
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesh import friends  # noqa: E402
from mesh.host import HostState, make_handler  # noqa: E402

WORDS = ("Here is a demo answer, typed out word by word so the page can be seen "
         "doing its thing. No model ran to make it. ").split(" ")
POOL_WORDS = "Scout's pool of devices answered this DEMO question. No model ran. ".split(" ")


# DEMO engine for the device check: the same status lines the real engine prints
# (mesh/webbk.py), on a timer, every one prefixed so the Details log says DEMO.
FAKE_ENGINE = r"""
const L = (say, s, ms) => new Promise((r) => setTimeout(() => { say(s); r(); }, ms));
// the device check (signature, GPU timing, memory test) is the REAL code: it
// reads this device and downloads nothing
export { collectSignature, gpuScore, memorySpike } from '/shader-real.js';
export async function clearSavedSlices(say) { say('all saved layers removed from this device', 'ok'); }
// DEMO Scout on the device: "loads" in a few steps, then types canned words
export async function startLocalScout({ say }) {
  for (let l = 0; l < 4; l++) await L(say, `scout: layer ${l} proven (${l + 1} of 4)`, 250);
  let busy = false;
  return { model: 'Qwen3-0.6B.q4 (DEMO)', get busy() { return busy; }, msPerToken: 60, engine: { shared: true, demo: true },
    async generate(messages, maxTokens, onText, stop) {
      busy = true;
      try {
        const words = 'This answer was typed on this device by the DEMO Scout. Nothing left the page.'.split(' ');
        for (const w of words) { if (stop && stop()) break; await new Promise((r) => setTimeout(r, 40)); onText(w + ' '); }
        return words.length;
      } finally { busy = false; }
    } };
}
export function startWorkerPage({ say, getLocalEngine }) {
  let name = 'device'; try { name = localStorage.getItem('qm_name') || 'Demo phone'; } catch (e) {}
  // the device counts as in the pool once its layers are in (like the real host)
  const seated = () => { try { if (!localStorage.getItem('qm_dev')) localStorage.setItem('qm_dev', 'demo-dev-1'); } catch (e) {} };
  // ?demo_partial=N: the device stops itself after proving N layers (what a phone
  // near its limit does), then the camp re-plans it at N
  const stopAt = +new URLSearchParams(location.search).get('demo_partial') || 0;
  const load = async (n, saved) => {
    for (let l = 0; l < n; l++) {
      if (stopAt && !saved && l === stopAt) {
        await L(say, `stopped at layer ${l}: layer ran 4.6x slower than the first (DEMO). This device holds ${l} layers`, 500);
        return false;
      }
      if (saved) await L(say, 'using saved layers (66 MB, checksum ok)', 150);
      else for (let mb = 0; mb <= 66; mb += 33) await L(say, `downloading ${l * 66 + mb}/${n * 66} MB`, 220);
      await L(say, `layer ${l} proven (${l + 1} of ${n})`, 250);
    }
    return true;
  };
  (async () => {
    await L(say, 'connecting as ' + name + ' (DEMO engine, nothing downloads)', 300);
    await L(say, 'connected to coordinator', 700);
    await L(say, 'measuring this device for the planner…', 500);
    await L(say, 'memory test: 256 MB ok (DEMO)', 600);
    await L(say, 'memory test: 448 MB held (ceiling) (DEMO)', 600);
    // ?demo_local=1: this device is quick enough to run Scout itself
    const local = !!new URLSearchParams(location.search).get('demo_local');
    try { localStorage.setItem('qm_scout_local', JSON.stringify(local ? { ok: true, model: 'Qwen3-0.6B.q4 (DEMO)', need_mb: 300, ms_per_token: 60, t: Date.now() }
      : { ok: false, why: 'it needs 700 MB and this device held 448 MB (DEMO)', t: Date.now() })); } catch (e) {}
    await L(say, local ? 'Scout can run on this device (Qwen3-0.6B.q4 (DEMO), about 60 ms per word)' : 'Scout will use the network: it needs 700 MB and this device held 448 MB (DEMO)', 300);
    await L(say, 'speed: 21.4 ms per layer, memory 448 MB (DEMO)', 300);
    const scoutPool = !!new URLSearchParams(location.search).get('demo_pool');
    await L(say, 'assigned "' + name + '" — layers 0:6' + (scoutPool ? ' (Scout)' : ''), 900);
    if (!(await load(6, false))) {
      await L(say, 'assigned "' + name + '" — layers 0:' + stopAt + ' (DEMO, re-planned)', 1500);
      await load(stopAt, true);
      seated(); await L(say, 'layers 0:' + stopAt + ' ready on this device', 400);
    } else { seated(); await L(say, 'layers 0:6 ready on this device', 400); }
    // ?demo_local=1&demo_pool=1: the camp asks this device to serve Scout's pool too;
    // the page hands over its own Scout copy (the real hand-over code in the page)
    if (scoutPool && local && getLocalEngine) {
      const e = await getLocalEngine({ pool: 'scout', model: 'Qwen3-0.6B.q4 (DEMO)', start: 0, end: 4 });
      say(e ? 'layers 0:4 ready on this device (the same copy Scout uses here)' : 'Scout pool: could not share this device\'s Scout', e ? 'ok' : 'bad');
    }
    await L(say, 'screen kept on while this page is open', 300);
    let n = 1; setInterval(() => say('forward #' + (n++) + ' done in 21.4 ms', 'ok'), 5000);
  })();
  return { name, go() {} };
}
"""


class FakeTok:
    def apply_chat_template(self, msgs, **_kw):
        return "\n".join(m["content"] for m in msgs)

    def encode(self, text, **_kw):
        return list(range(len(text.split())))


FAIL = {"crew": False, "scout": False}     # /demo/set?crew=fail: the next answers raise


class FakeModel:
    def __init__(self, delay, kind="crew"):
        self.tokenizer = FakeTok()
        self.delay = delay
        self.kind = kind

    def generate_ids(self, ids, max_tokens, temperature, on_token):
        words = POOL_WORDS if getattr(self, "pipeline", None) is not None else WORDS
        for i, w in enumerate(words[:max_tokens]):
            if FAIL[self.kind] and i == 3:
                raise RuntimeError(f"DEMO: the {self.kind} model failed on purpose")
            time.sleep(self.delay)
            on_token(i, w + " ")


class FakeLight:
    name, state, error = "Qwen3-1.7B (DEMO)", "ready", ""

    def __init__(self):
        self.coord = FakeModel(0.06, "scout")

    def run(self, messages, max_tokens, emit):
        self.coord.generate_ids([], max_tokens, 0.0, lambda _t, w: emit(w))


class FakePipeline:
    stages = []

    def check_alive(self, timeout=5.0):
        return True


class DroppedPipeline:
    def check_alive(self, timeout=5.0):
        raise RuntimeError("DEMO: a Scout pool device dropped")


class FakePeer:
    def __init__(self, name, dev, work):
        self.name, self.dev, self.forwards_ok = name, dev, work


class FakeFleet:
    status = "DEMO: 3 devices serving"
    peers = {i: FakePeer(n, d, w) for i, (n, d, w) in enumerate([
        ("iPhone 11 Pro", "demo-dev-1", 412), ("iPad 8", "demo-dev-2", 388),
        ("Windows laptop", "demo-dev-3", 951), ("iPhone XR", "demo-dev-4", 0), ("Pixel 7", "demo-dev-5", 120)])}

    def summary(self):
        return {"status": self.status, "mac_layers": 24, "devices": [
            {"name": "iPhone 11 Pro", "kind": "ios-webgpu", "layers": [0, 3], "state": "serving",
             "ms_per_layer": 21.8},
            {"name": "iPad 8", "kind": "ios-webgpu", "layers": [3, 6], "state": "serving",
             "ms_per_layer": 24.0},
            {"name": "Windows laptop", "kind": "webgpu", "layers": [6, 14], "state": "serving",
             "ms_per_layer": 20.9},
            {"name": "iPhone XR", "kind": "ios-webgl", "layers": None, "state": "standby"},
            {"name": "Pixel 7", "kind": "webgpu", "layers": [0, 28], "state": "serving", "pool": "scout",
             "ms_per_layer": 3.1}]}


def make_empty_state():
    """--empty: a real host's view with nothing connected and no models (no fake data)."""
    state = HostState("models/Qwen3-14B", 5120, "demo")
    friends.attach(state)
    return state


def make_state():
    state = HostState("models/Qwen3-14B (DEMO)", 5120, "demo")
    state.demo = True
    state.fleet = FakeFleet()
    state.pipeline = FakePipeline()
    state.coordinator = FakeModel(0.35)
    friends.attach(state)
    state.light = FakeLight()
    state.demo_regions = [   # DEMO regions (made up)
        {"name": "Upstate", "spot": "na-east", "online": 6, "available": 4, "active": 3, "you": True},
        {"name": "Rockies", "spot": "na-west", "online": 9, "available": 7, "active": 0, "you": False},
        {"name": "Lisbon", "spot": "europe", "online": 4, "available": 3, "active": 3, "you": False},
        {"name": "Osaka", "spot": "asia", "online": 2, "available": 2, "active": 0, "you": False}]
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--bind", default="127.0.0.1",
                    help="0.0.0.0 lets a page opened by LAN address act as a non-host device")
    ap.add_argument("--empty", action="store_true", help="nothing connected, no models, no DEMO data")
    ap.add_argument("--tls", action="store_true",
                    help="HTTPS with the host's self-signed cert: phones only expose WebGPU on secure pages")
    args = ap.parse_args()
    state = make_empty_state() if args.empty else make_state()
    saved = {"coordinator": state.coordinator, "light": state.light}
    base = make_handler(state)

    class Demo(base):
        def do_GET(self):  # noqa: N802
            # /demo/seed?to=/&conv=<url-encoded JSON>&theme=..&mode=..: pre-fill the
            # page's saved conversation (localStorage), then open the real page.
            # Screenshots only; the DEMO banner still shows on the page.
            if self.path.startswith("/demo/set"):
                # /demo/set?crew=up|down|fail&scout=up|down|fail : drive failure states
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                pool = (q.get("pool") or [""])[0]       # /demo/set?pool=up|dropped|off: Scout's pool
                if pool == "up":
                    state.scout_pool = FakeModel(0.05, "scout")
                    state.scout_pool.pipeline = FakePipeline()
                    state.scout_pool_info = {"devices": ["Pixel 7 (DEMO)", "iPad Air (DEMO)"], "ms_per_token": 90}
                elif pool == "dropped":
                    state.scout_pool = FakeModel(0.05, "scout")
                    state.scout_pool.pipeline = DroppedPipeline()
                    state.scout_pool_info = {"devices": ["Pixel 7 (DEMO)"], "ms_per_token": 90}
                elif pool == "off":
                    state.scout_pool = None
                for kind, attr in (("crew", "coordinator"), ("scout", "light")):
                    v = (q.get(kind) or [""])[0]
                    if v:
                        FAIL[kind] = v == "fail"
                        setattr(state, attr, None if v == "down" else saved[attr])
                self._send(200, json.dumps({"fail": FAIL, "crew": state.coordinator is not None,
                                            "scout": state.light is not None}).encode(), "application/json")
                return
            if self.path.split("?")[0] == "/scout/local/info" and not args.empty:
                self._send(200, json.dumps({"available": True, "model": "Qwen3-0.6B.q4 (DEMO)", "path_name": "Qwen3-0.6B",
                                            "layers": 4, "need_mb": 300, "max_ms_per_token": 125, "max_ctx": 1024,
                                            "eos": [151645, 151643], "demo": True}).encode(), "application/json")
                return
            if self.path.split("?")[0] == "/shader-real.js":
                from mesh.host import code_version
                from mesh.webbk import ENGINE_JS, SHADER
                body = ("window.SHADER_SRC = " + json.dumps(SHADER) + ";\n"
                        + f"const CODE_VERSION = {json.dumps(code_version())};\n" + ENGINE_JS)
                self._send(200, body.encode(), "text/javascript; charset=utf-8")
                return
            if self.path.split("?")[0] == "/shader.js" and not args.empty:
                self._send(200, FAKE_ENGINE.encode(), "text/javascript; charset=utf-8")
                return
            if self.path.startswith("/demo/seed"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                js = "".join(f"localStorage.setItem({json.dumps(k)}, {json.dumps(q[k][0])});"
                             for k in ("ndc_conv2", "ndc_db", "ndc_theme", "ndc_calm", "ndc_joined", "ndc_seen", "ndc_token") if k in q)
                to = q.get("to", ["/"])[0]
                w = q.get("frame", [""])[0]      # phone width: Chrome windows can't go below 500 px
                go = (f"document.body.innerHTML='<iframe src=\"'+{json.dumps(to)}+'\" style=\"border:0;width:{int(w)}px;height:100vh\"></iframe>';"
                      if w else f"location.replace({json.dumps(to)});")
                page = f"<body style=margin:0><script>{js}{go}</script></body>"
                self._send(200, page.encode(), "text/html")
                return
            super().do_GET()

    server = ThreadingHTTPServer((args.bind, args.port), Demo)
    if args.tls:
        from mesh.tlscert import ensure_cert, wrap_server
        cert, key, _ = ensure_cert()
        wrap_server(server, cert, key)
    scheme = "https" if args.tls else "http"
    print(f"DEMO friends pages: {scheme}://127.0.0.1:{args.port}/  (device check: /probe?token=demo)", flush=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
