"""Host: serve a browser worker page and accept remote workers over WebSocket.

    python -m mesh.cli host --model models/Qwen3-0.6B --layers 0:4 --tls

Phones cannot accept inbound connections, so the phone opens a WebSocket to this
process and then behaves exactly like any other worker: the coordinator drives it
with `forward`/`reset`/`truncate`/`stats` frames.

`--check` runs a single parity probe over the wire: it sends one activation,
receives the result, and compares it against torch.
"""
from __future__ import annotations

import json
import os
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import public
from .link import lan_addresses
from .wsproto import WSSocket, handshake

WORKER_PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nodatacentersjustfriends — worker</title>
<style>
 :root { color-scheme: dark; }
 body { font: 15px/1.5 -apple-system, system-ui, sans-serif; margin: 0;
        background: #0e1116; color: #e6e9ef; }
 main { max-width: 680px; margin: 0 auto; padding: 22px 20px 50px; }
 h1 { font-size: 19px; margin: 0 0 6px; }
 pre { background: #151a22; border: 1px solid #242a35; border-radius: 10px;
       padding: 14px; white-space: pre-wrap; }
 .ok { color: #6ee7a8; } .bad { color: #ff8080; } .muted { color: #8b94a7; }
 #btn { padding: 10px 18px; border-radius: 9px; border: 0; background: #4f7cff;
        color: #fff; font: inherit; font-weight: 600; }
 #chat { margin: 18px 0; }
 #ask { display: flex; gap: 8px; }
 #prompt { flex: 1; min-width: 0; padding: 10px 12px; border-radius: 9px;
           border: 1px solid #2c3442; background: #151a22; color: #e6e9ef; font: inherit; }
 #send { padding: 10px 16px; border-radius: 9px; border: 0; background: #2fb37a;
         color: #fff; font: inherit; font-weight: 600; }
 #send:disabled { opacity: .5; }
 #answer { min-height: 1.5em; }
 #stats { font-size: 13px; }
</style></head>
<body><main>
<h1>Contribute this device</h1>
<p class="muted">Keeps this tab in the foreground. The coordinator sends layer work
here; nothing else is uploaded.</p>
<button id="btn" onclick="go()">Start contributing</button>
<button id="clear" onclick="clearSaved()" style="margin-left:8px;padding:10px 14px;border-radius:9px;border:1px solid #2c3442;background:transparent;color:#e6e9ef;font:inherit">Remove saved layers</button>
<p class="muted">Starts automatically and reconnects by itself. The button is only a fallback.</p>
<p style="margin:10px 0 4px"><span id="me" style="font-weight:600"></span>
<a href="#" id="rename" style="margin-left:8px;color:#8fb0ff;font-size:13px">rename</a></p>
<div id="fleet" class="muted" style="font-size:13px;line-height:1.6"></div>
<section id="chat">
<form id="ask" autocomplete="off">
  <input id="prompt" placeholder="Ask the mesh something" enterkeyhint="send">
  <button id="send" type="submit">Ask</button>
</form>
<pre id="answer" class="muted">This device helps run the model and can ask it too.
Keep this tab open while it answers.</pre>
<div id="stats" class="muted"></div>
</section>
<pre id="log">idle</pre>
<script type="module">
import { startWorkerPage, clearSavedSlices } from '/shader.js';
const el = document.getElementById('log');
const lines = [];
const say = (s, cls) => {
  lines.push(cls ? `<span class="${cls}">${s}</span>` : s);
  el.innerHTML = lines.slice(-14).join('\\n');
};
// Starts by itself and keeps itself connected (see startWorkerPage in the
// engine code, which the device simulator runs too).
let page = null;
function go() {
  if (page) { page.go(); return; }
  page = startWorkerPage({ say, reload: () => location.reload() });
  document.getElementById('me').textContent = 'This device: ' + page.name;
}
window.go = go;
window.clearSaved = () => clearSavedSlices(say);
// Safari never tells a page its exact model, so the host guesses from the
// screen ('iPhone X/XS/11 Pro/mini'). Name it once here ('iPhone 11 Pro'); the
// device remembers and the host uses that name from then on.
document.getElementById('rename').addEventListener('click', (ev) => {
  ev.preventDefault();
  const now = (document.getElementById('me').textContent || '').replace('This device: ', '');
  const typed = (prompt('Name this device (e.g. iPhone 11 Pro, iPad 8):', now) || '').trim();
  if (!typed) return;
  try { localStorage.setItem('qm_name', typed.slice(0, 32)); } catch (e) {}
  location.reload();
});
// Every device in the mesh, so a missing one is easy to spot from any device.
const fleetEl = document.getElementById('fleet');
async function showFleet() {
  try {
    const s = await (await fetch('/status', { cache: 'no-store' })).json();
    if (!s.devices) { fleetEl.textContent = ''; return; }
    const mark = { serving: '●', standby: '○', missing: '✕' };
    fleetEl.innerHTML = '<b>' + (s.status || '') + '</b><br>' + s.devices.map((d) =>
      `${mark[d.state] || '?'} ${d.name}${d.layers ? ' · layers ' + d.layers.join('-') : ''}` +
      (d.ms_per_layer && d.ms_per_layer < 1e5 ? ` <span class="muted">· ${d.ms_per_layer} ms/layer · ${d.round_trip_ms} ms trip · fits ${d.max_layers}` +
        `${d.kind && d.kind.includes('webgl') ? ' · WebGL' : d.kind && d.kind.includes('cpu') ? ' · CPU' : ''}</span>` : '') +
      `${d.state === 'missing' ? ' <span class="bad">missing: open or reload its page</span>' : ''}` +
      `${d.state === 'standby' ? ' <span class="muted">standby</span>' : ''}`).join('<br>') +
      (s.mac_layers ? `<br>● host Mac · ${s.mac_layers} layers` : '');
  } catch (e) { /* host restarting */ }
}
setInterval(showFleet, 4000);
showFleet();
// Ask from this same tab: if this device opened a separate chat tab, iOS would
// pause this one and the model's layers that live here would stall mid-answer.
const form = document.getElementById('ask');
const promptEl = document.getElementById('prompt');
const sendEl = document.getElementById('send');
const answerEl = document.getElementById('answer');
const statsEl = document.getElementById('stats');
form.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const prompt = promptEl.value.trim();
  if (!prompt) return;
  sendEl.disabled = true;
  promptEl.blur();
  answerEl.className = '';
  answerEl.textContent = '';
  statsEl.textContent = 'thinking…';
  const t0 = performance.now();
  let first = 0, chars = 0;
  try {
    const resp = await fetch('/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, max_tokens: 200 }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: 'HTTP ' + resp.status }));
      throw new Error(err.error || ('HTTP ' + resp.status));
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const text = dec.decode(value, { stream: true });
      if (text && !first) first = performance.now();
      chars += text.length;
      answerEl.textContent += text;
      statsEl.textContent = 'answering…';
    }
    const secs = (performance.now() - t0) / 1000;
    statsEl.textContent = `answered in ${secs.toFixed(1)} s` +
      (first ? ` · first words after ${((first - t0) / 1000).toFixed(1)} s` : '');
  } catch (e) {
    answerEl.className = 'bad';
    answerEl.textContent = 'could not ask: ' + e.message;
    statsEl.textContent = '';
  } finally {
    sendEl.disabled = false;
  }
});
go();
</script>
</main></body></html>
"""


class HostState:
    def __init__(self, model_path: str, hidden: int, token: str):
        self.model_path = model_path
        self.hidden = hidden
        self.token = token
        self.workers: dict[str, object] = {}
        self.assigned: dict[str, bool] = {}
        self.pipeline = None
        self.coordinator = None
        self.model_id = "model"
        self.chat_lock = threading.Lock()
        # throughput mode: up to this many chats in the chain at once, each with
        # its own session (KV) on every device; pages keep 4 sessions
        self.chat_slots = threading.BoundedSemaphore(int(__import__("os").environ.get("NODATACENTERSJUSTFRIENDS_CHATS", "4")))
        self.lock = threading.Event()
        self.done = threading.Event()
        self.max_workers = 1
        self.vacant: list = []          # browser stages whose device dropped
        self.have: dict[str, set] = {}  # device name -> {"model:start-end"} it holds
        self.dev: dict[str, str] = {}   # seat name -> stable device id from the page
        self.seat_lock = threading.Lock()
        self.fleet = None               # mesh.fleet.Fleet under --plan auto
        self.bits = 8                   # device slices: 8 = int8 rows, 4 = Q4 groups

    def mark_vacant(self, stage) -> None:
        with self.seat_lock:
            if self.workers.get(stage.name) is stage.conn:
                self.workers.pop(stage.name, None)
            if stage not in self.vacant:
                self.vacant.append(stage)
        print(json.dumps({"event": "seat_open", "worker": stage.name,
                          "layers": list(stage.layers)}), flush=True)

    def take_vacant(self):
        with self.seat_lock:
            return self.vacant.pop(0) if self.vacant else None

    def wait_for(self, count: int, timeout: float) -> bool:
        deadline = __import__("time").time() + timeout
        while len(self.workers) < count:
            if __import__("time").time() > deadline:
                return False
            self.lock.wait(0.25)
            self.lock.clear()
        return True


def code_version() -> str:
    """Hash of the page + engine code: pages redial when it is unchanged and
    reload only when it changed (a reload drops the screen wake lock)."""
    import hashlib

    from .webbk import ENGINE_JS, SHADER

    from .friends_ui import APP_PAGE   # devices run the friends app now
    return hashlib.sha1((SHADER + ENGINE_JS + WORKER_PAGE + APP_PAGE).encode()).hexdigest()[:12]


def make_handler(state: HostState):
    from . import friends
    from .webbk import ENGINE_JS, SHADER

    friends.attach(state)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - stdlib API
            route = self.path.split("?")[0]
            if not public.gate(self, state, "GET"):       # online: invite + allow-list + limits
                return
            if friends.handle_get(self, state, route):
                return
            if route == "/classic":
                from .webui import PAGE

                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                return
            if route == "/status":
                stages = ([{"name": st.name, "layers": list(st.layers)}
                           for st in state.pipeline.stages] if state.pipeline else [])
                info = {"model": state.model_id, "peers": stages, "code": code_version()}
                if state.fleet is not None:
                    info.update(state.fleet.summary())
                body = json.dumps(info).encode()
                self._send(200, body, "application/json")
                return
            if route == "/memtest":
                # How much GPU memory can this browser really hold? Allocates and
                # fills 64 MB buffers until it fails or the page dies; every step
                # is reported, so the last report is the answer even after a kill.
                page = """<!doctype html><meta name=viewport content="width=device-width">
<title>GPU memory test</title><body style="font:16px system-ui;padding:16px">
<h3>GPU memory test</h3><button id=go style="font-size:20px">Start</button><pre id=out></pre>
<script>
const out=document.getElementById('out');const say=t=>{out.textContent+=t+'\\n';
 fetch('/diag/report?msg='+encodeURIComponent('memtest '+t)).catch(()=>{});};
document.getElementById('go').onclick=async()=>{
 if(!navigator.gpu){say('no WebGPU');return;}
 const a=await navigator.gpu.requestAdapter();const lim=a.limits;
 const d=await a.requestDevice({requiredLimits:{maxBufferSize:lim.maxBufferSize,
   maxStorageBufferBindingSize:lim.maxStorageBufferBindingSize}});
 say('ua '+navigator.userAgent.slice(0,90));
 say('maxBufferSize MB '+(lim.maxBufferSize/2**20|0)+' maxStorageBinding MB '+(lim.maxStorageBufferBindingSize/2**20|0));
 let lost=false;d.lost.then(i=>{lost=true;say('DEVICE LOST: '+i.message);});
 const MB=64,keep=[],fill=new Uint8Array(MB*2**20).fill(7);
 for(let i=1;i<=256&&!lost;i++){
  d.pushErrorScope('out-of-memory');
  const b=d.createBuffer({size:MB*2**20,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
  d.queue.writeBuffer(b,0,fill);await d.queue.onSubmittedWorkDone();
  const err=await d.popErrorScope();
  if(err){say('out of memory at '+(i*MB)+' MB');break;}
  keep.push(b);if(i%4==0)say('ok '+(i*MB)+' MB');
 }
 say('done: held '+(keep.length*MB)+' MB');};
</script>"""
                self._send(200, page.encode(), "text/html; charset=utf-8")
                return
            if route == "/bench/echo":
                # Pass-through benchmark (ChatGPT/WiCi idea, 11-18): send a
                # token-sized activation round the chain with NO compute, to
                # measure the protocol's own ceiling in tokens/s.
                from urllib.parse import parse_qs, urlparse

                q = parse_qs(urlparse(self.path).query)
                rounds = min(int((q.get("n") or ["100"])[0]), 2000)
                size = int((q.get("bytes") or [str(state.hidden * 2)])[0])
                stages = [st for st in (state.pipeline.stages if state.pipeline else [])
                          if isinstance(st, WSStage)]
                if not stages:
                    self._send(503, b'{"error":"no devices in the chain"}', "application/json")
                    return
                import time as _t

                blob = bytes(size)
                per = {st.name: [] for st in stages}
                page = {st.name: [] for st in stages}
                with state.chat_slots:
                    t0 = _t.perf_counter()
                    for _ in range(rounds):
                        for st in stages:
                            a = _t.perf_counter()
                            reply, _payload = st._call({"op": "echo", "bytes": size}, blob,
                                                       timeout=10)
                            per[st.name].append((_t.perf_counter() - a) * 1000)
                            page[st.name].append(float(reply.get("q_ms", 0)) +
                                                 float(reply.get("page_ms", 0)))
                    total = _t.perf_counter() - t0

                def pct(v, k):
                    v = sorted(v)
                    return round(v[min(len(v) - 1, int(len(v) * k))], 1)
                out = {"rounds": rounds, "bytes_each_way": size,
                       "loop_ms": round(total * 1000 / rounds, 1),
                       "ceiling_tokens_per_s": round(rounds / total, 1),
                       "hops": {n: {"median_ms": pct(v, 0.5), "p90_ms": pct(v, 0.9),
                                    "min_ms": round(min(v), 1),
                                    "page_median_ms": pct(page[n], 0.5)}
                                for n, v in per.items()}}
                print(json.dumps({"event": "echo_bench", **out}), flush=True)
                self._send(200, json.dumps(out, indent=1).encode(), "application/json")
                return
            if route == "/diag/report":
                from urllib.parse import parse_qs, urlparse

                query = parse_qs(urlparse(self.path).query)
                message = (query.get("msg") or [""])[0][:400]
                print(json.dumps({"event": "page_diag", "worker": query.get("name", [""])[0],
                                  "msg": message}), flush=True)
                self._send(200, b'{"ok":true}', "application/json")
                return
            if route == "/worker/classic":
                self._send(200, WORKER_PAGE.encode(), "text/html; charset=utf-8")
                return
            if route == "/shader.js":
                body = ("window.SHADER_SRC = " + json.dumps(SHADER) + ";\n"
                        + f"const CODE_VERSION = {json.dumps(code_version())};\n" + ENGINE_JS)
                self._send(200, body.encode(), "text/javascript; charset=utf-8")
                return
            if route == "/shard":
                from urllib.parse import parse_qs, urlparse

                query = parse_qs(urlparse(self.path).query)
                start = int(query.get("start", ["0"])[0])
                end = int(query.get("end", ["1"])[0])
                from .shard import get_shard

                # ?model=<Scout's small model>: slices for Scout running on a device
                # (always 4-bit); anything else is the crew model
                path, bits = state.model_path, state.bits
                want = (query.get("model") or [""])[0]
                light = getattr(getattr(state, "light", None), "path", None)
                if want and light and want == Path(light).name:
                    path, bits = light, 4
                elif want and want != Path(state.model_path).name:
                    self._send(404, b'{"error":"no such model on this camp"}', "application/json")
                    return
                from .memguard import NoRoom
                from .shard import get_manifest
                try:
                    if query.get("meta"):
                        manifest, blob = get_manifest(path, start, end, bits=bits), b""
                    else:
                        manifest, blob = get_shard(path, start, end, bits=bits)
                except NoRoom as exc:            # the host would rather wait than crash
                    self._send(503, json.dumps({"error": str(exc)}).encode(), "application/json")
                    return
                if query.get("meta"):
                    self._send(200, json.dumps(manifest).encode(), "application/json")
                else:
                    view = memoryview(blob)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    public.send_capped(self, view)    # paced when it leaves through the tunnel
                return
            if route == "/ws":
                self._upgrade()
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def _upgrade(self) -> None:
            from urllib.parse import parse_qs, urlparse

            query = parse_qs(urlparse(self.path).query)
            token = (query.get("token") or [""])[0]
            name = (query.get("name") or ["browser"])[0]
            if token != state.token:
                self._send(403, b'{"error":"bad token"}', "application/json")
                return
            # BaseHTTPRequestHandler has already consumed the request head, so the
            # 101 must be built from self.headers rather than re-read from the
            # socket (re-reading would block forever).
            key = self.headers.get("Sec-WebSocket-Key")
            if not key:
                self._send(400, b'{"error":"missing websocket key"}', "application/json")
                return
            import base64
            import hashlib

            accept = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
            ).decode()
            self.wfile.write(
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n".encode()
            )
            self.wfile.flush()
            # Send each frame immediately. Without TCP_NODELAY the last partial
            # packet of a multi-packet frame waits for the device to ACK the
            # earlier ones, and phones delay ACKs: tiny pings took ~6.5 ms but
            # 10 KB activation frames cost 15-160 ms per hop (2026-11-16).
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            sock = WSSocket(self.connection, "/ws", dict(self.headers.items()))
            if state.fleet is not None:
                if not public.ws_open(self):          # per-address / total device caps
                    self.close_connection = True
                    return
                try:
                    state.fleet.join(sock, query)
                finally:
                    public.ws_closed(self)
                self.close_connection = True
                return
            dev = (query.get("dev") or [""])[0][:32]
            if dev:
                self._replace_own_seat(dev)
            if state.pipeline is not None:
                self._rejoin(sock, dev)
                return
            if len(state.workers) >= state.max_workers:
                from .protocol import send_frame as _send

                try:
                    _send(sock, {"op": "hello", "ok": False,
                                 "error": f"this host accepts {state.max_workers} "
                                          f"worker(s) and already has "
                                          f"{len(state.workers)}; start the host with "
                                          f"--workers N for more devices"})
                finally:
                    sock.close()
                print(json.dumps({"event": "worker_rejected", "reason": "full"}),
                      flush=True)
                return
            # Every device opens the same URL, so names collide ("device").
            # Make each one unique instead of refusing the second phone.
            base, suffix = name, 2
            while name in state.workers:
                name = f"{base}-{suffix}"
                suffix += 1
            from .protocol import Connection, recv_frame, send_frame

            conn = Connection(sock, f"ws:{name}")
            state.have[name] = set(filter(None, (query.get("have") or [""])[0].split(",")))
            if dev:
                state.dev[name] = dev
            state.assigned[name] = True
            state.workers[name] = conn
            state.lock.set()
            print(json.dumps({"event": "worker_connected", "name": name}), flush=True)
            # Keep this connection open for the coordinator thread, which owns all
            # reads from here on. Reading here too would steal its replies.
            try:
                while not state.done.wait(0.25):
                    pass
            except KeyboardInterrupt:
                pass
            print(json.dumps({"event": "worker_released", "name": name}), flush=True)

        def _replace_own_seat(self, dev: str) -> None:
            """The same device connected again, so its old connection is dead or
            stale. Free that seat now instead of refusing the device as "full"."""
            old = [n for n, d in list(state.dev.items()) if d == dev]
            for name in old:
                stage = None
                if state.pipeline is not None:
                    stage = next((s for s in state.pipeline.stages
                                  if isinstance(s, WSStage) and s.name == name), None)
                if stage is not None and not stage._closed:
                    stage._lost("the device reconnected")
                elif stage is None:
                    conn = state.workers.pop(name, None)
                    try:
                        if conn is not None:
                            conn.sock.close()
                    except OSError:
                        pass
                state.dev.pop(name, None)
                print(json.dumps({"event": "seat_replaced", "worker": name}), flush=True)

        def _rejoin(self, sock, dev: str = "") -> None:
            """A device connects after the run started: give it a dropped seat."""
            from .protocol import Connection, ProtocolError, recv_frame, send_frame
            from .wsproto import WSError

            stage = state.take_vacant()
            if stage is None:
                try:
                    send_frame(sock, {"op": "hello", "ok": False, "full": True,
                                      "error": "every seat is taken; this page will "
                                               "keep checking"})
                finally:
                    sock.close()
                print(json.dumps({"event": "worker_rejected", "reason": "full"}),
                      flush=True)
                return
            start, end = stage.layers
            try:
                send_frame(sock, {"op": "hello", "proto": 1, "token": state.token,
                                  "name": stage.name, "model": state.model_id,
                                  "start": start, "end": end, "session": "probe"})
                reply, _ = recv_frame(sock)
                while reply.get("op") in ("progress", "tick"):
                    reply, _ = recv_frame(sock)
                if not reply.get("ok"):
                    raise RuntimeError(reply.get("error"))
            except (OSError, ConnectionError, ProtocolError, WSError, RuntimeError) as exc:
                state.mark_vacant(stage)
                print(json.dumps({"event": "rejoin_failed", "worker": stage.name,
                                  "error": f"{type(exc).__name__}: {exc}"}), flush=True)
                try:
                    sock.close()
                except OSError:
                    pass
                return
            conn = Connection(sock, f"ws:{stage.name}")
            stage.rebind(conn)
            with state.seat_lock:
                state.workers[stage.name] = conn
                if dev:
                    state.dev[stage.name] = dev
            print(json.dumps({"event": "worker_rejoined", "worker": stage.name,
                              "layers": [start, end]}), flush=True)
            try:
                while not state.done.wait(0.25):
                    pass
            except KeyboardInterrupt:
                pass

        def do_POST(self) -> None:  # noqa: N802 - stdlib API
            if not public.gate(self, state, "POST"):
                return
            if friends.handle_post(self, state, self.path.split("?")[0]):
                return
            if self.path.split("?")[0] != "/chat":
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            coordinator = state.coordinator
            if coordinator is None:
                why = state.fleet.status if state.fleet is not None else "no workers connected yet"
                self._send(503, json.dumps({"error": why}).encode(), "application/json")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 64_000:
                    raise ValueError("bad request size")
                payload = json.loads(self.rfile.read(length))
                prompt = payload.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("prompt required")
                max_tokens = min(int(payload.get("max_tokens", 96)), 512)
                mode = payload.get("mode", "plain")
                opts = {"window": int(payload.get("window", 6)),
                        "lookup": bool(payload.get("lookup", True)),
                        "close_enough": bool(payload.get("close_enough", False)),
                        "wan_ms": float(payload.get("wan_ms", 0) or 0),
                        "depth": int(payload.get("depth", 2)),
                        "draft_noise": float(payload.get("draft_noise", 0) or 0),
                        "draft": payload.get("draft") or None,
                        "spare": bool(payload.get("spare", False)),
                        "spare_window": int(payload.get("spare_window", 3)),
                        "fork_conf": float(payload.get("fork_conf", 0.8))}
            except (ValueError, json.JSONDecodeError) as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode(),
                           "application/json")
                return


            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True

            produced = {"tokens": 0, "chars": 0}

            def emit(_token: int, text: str) -> None:
                produced["tokens"] += 1
                produced["chars"] += len(text)
                try:
                    self.wfile.write(text.encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    raise KeyboardInterrupt

            try:
                with state.chat_slots:
                    state.pipeline.check_alive(timeout=5.0)
                    # Each chat has its own session id (coordinator), so its KV
                    # lives apart on every device and is freed when it ends.
                    if state.chat_slots._value == state.chat_slots._initial_value - 1:
                        for st in state.pipeline.stages:   # alone: fresh per-word stats
                            st.timeline = [0, 0.0, 0.0]
                            st.page_split = [0.0, 0.0]
                    t_chat = __import__("time").perf_counter()
                    WAN["ms"] = opts["wan_ms"]
                    if mode == "spec":          # 11-25: Scout guesses k tokens, crew checks them in one trip
                        res = _run_spec(state, coordinator, prompt, max_tokens, opts, emit,
                                        int(payload.get("k", 4)))
                        print(json.dumps({"event": "spec_done", "prompt": prompt[:60], **res}), flush=True)
                        WAN["ms"] = 0.0
                        return
                    if mode == "stream":
                        out = _run_stream(state, coordinator, prompt, max_tokens, opts, emit)
                        print(json.dumps({"event": "stream_done", "prompt": prompt[:60],
                                          **{k: v for k, v in out.items() if k != "tokens"},
                                          "token_ids": out["tokens"][out["prompt_tokens"]:]}),
                              flush=True)
                        WAN["ms"] = 0.0
                        return
                    result = coordinator.generate(prompt, max_tokens=max_tokens,
                                                  temperature=0.0, on_token=emit)
                    WAN["ms"] = 0.0
                    timing = _token_timing(result)
                    produced["wall_s"] = round(__import__("time").perf_counter() - t_chat, 2)
                    produced["in_flight"] = (state.chat_slots._initial_value
                                             - state.chat_slots._value)
                    print(json.dumps({"event": "chat_done", **produced, "token_ids": result.tokens[result.prompt_tokens:],
                                      "prompt_tokens": result.prompt_tokens,
                                      "generated": len(result.tokens) - result.prompt_tokens,
                                      "text": result.text[:80],
                                      "timing": timing,
                                      "timeline": word_timeline(state.pipeline,
                                                                timing.get("ms_per_token")),
                                      "stages": [st.stats() for st in
                                                 state.pipeline.stages]}), flush=True)
            except KeyboardInterrupt:
                print(json.dumps({"event": "chat_aborted", **produced}), flush=True)
                return
            except Exception as exc:  # noqa: BLE001 - surface it in the page
                import traceback

                traceback.print_exc()
                print(json.dumps({"event": "chat_error", "error": str(exc)}), flush=True)
                try:
                    self.wfile.write(f"\n[error: {exc}]".encode())
                except OSError:
                    pass

        def log_message(self, *args) -> None:
            return

    return Handler


_DRAFT_LOCK = threading.Lock()


def _run_spec(state, coordinator, prompt, max_tokens, opts, emit, k):
    """k-token speculative decoding with a Drafter (default Scout's 1.7B, 4-bit on the Mac)."""
    import os
    import time as _t

    from .stream import DraftAdapter, Drafter, ScoutDraft

    light = getattr(state, "light", None)
    if not opts.get("draft") and light is not None and light.state == "ready":
        guesser = ScoutDraft(light)          # Scout's loaded model guesses: no second copy
    else:
        want = opts.get("draft") or os.environ.get("NODATACENTERSJUSTFRIENDS_LIGHT") or "models/Qwen3-1.7B"
        with _DRAFT_LOCK:
            pool = state.__dict__.setdefault("drafters", {})
            if want not in pool:
                pool[want] = Drafter(want)
        guesser = DraftAdapter(pool[want], Path(want).name)
    old = coordinator.draft
    coordinator.draft = guesser
    try:
        t0 = _t.perf_counter()
        r = coordinator.generate(prompt, max_tokens=max_tokens, temperature=0.0, on_token=emit,
                                 speculate_k=max(1, min(int(k), 7)))
        wall = _t.perf_counter() - t0
    finally:
        coordinator.draft = old
    gen = len(r.tokens) - r.prompt_tokens
    sp = r.speculation or {}
    return {"k": k, "generated": gen, "decode_ms": round(r.decode_ms, 1), "prefill_ms": round(r.prefill_ms, 1),
            "tok_per_s": round(gen / (r.decode_ms / 1000.0), 2) if r.decode_ms else None,
            "wall_s": round(wall, 2), "rounds": sp.get("rounds"), "accepted": sp.get("accepted"),
            "drafted": sp.get("drafted"), "acceptance_rate": round(sp.get("acceptance_rate", 0), 3),
            "tokens_per_trip": round(gen / sp["rounds"], 2) if sp.get("rounds") else None,
            "text": r.text[:120], "token_ids": r.tokens[r.prompt_tokens:]}


def _run_stream(state, coordinator, prompt, max_tokens, opts, emit):
    """Assembly-line generation (mesh/stream.py) with the Mac's small drafter."""
    import os

    from .stream import Drafter, generate_stream

    # NODATACENTERSJUSTFRIENDS_DRAFT may list several drafters ("models/Qwen3-1.7B,models/Qwen3-0.6B");
    # the first is the default, a request picks another with "draft": "<path>"
    paths = [p for p in os.environ.get("NODATACENTERSJUSTFRIENDS_DRAFT", "").split(",") if p]
    opts = dict(opts)
    want = opts.pop("draft", None) or (paths[0] if paths else None)
    drafter = None
    if want:
        with _DRAFT_LOCK:
            pool = state.__dict__.setdefault("drafters", {})
            if want not in pool:
                pool[want] = Drafter(want)
                print(json.dumps({"event": "drafter_ready", "model": want}), flush=True)
            drafter = pool[want]
    ids = coordinator.chat_ids(prompt)
    res = generate_stream(coordinator, drafter, ids, max_tokens=max_tokens, on_token=emit, **opts)
    if isinstance(res, dict):
        res["drafter"] = want
    return res


def serve_host(model_path: str, layers: tuple[int, int], token: str, host: str,
               port: int, tls: bool, check: bool, workers: int = 1,
               phone_layers: int = 0, generate: bool = False,
               prompt: str = "In two sentences, what is a peer-to-peer inference pod?",
               max_tokens: int = 48, rows: int = 1, chat: bool = False,
               plan: str = "even", mac_max_layers: int = 0,
               desktop_budget_mb: int = 0, budgets: dict | None = None,
               grace: float = 30.0, settle: float = 3.0, load_idle: float = 45.0,
               mac_int8: bool = False, bits: int = 8) -> int:
    from .qwen3 import load_config

    cfg, _ = load_config(model_path)
    MAC_WEIGHTS["int8"] = bool(mac_int8)
    MAC_WEIGHTS["format"] = "q4" if bits == 4 else "int8"
    state = HostState(model_path, cfg.hidden, token)
    state.bits = bits
    _HAVE_REF["have"] = state.have
    state.max_workers = max(1, workers)
    handler = make_handler(state)
    server = ThreadingHTTPServer((host, port), handler)
    scheme = "http"
    if tls:
        from .tlscert import ensure_cert, wrap_server

        cert, key, _created = ensure_cert()
        wrap_server(server, cert, key)
        scheme = "https"

    threading.Thread(target=server.serve_forever, daemon=True).start()
    addresses = lan_addresses() or ["127.0.0.1"]
    links = [f"{scheme}://{a}:{port}" for a in addresses]
    worker_url = f"{links[0]}/worker?token={token}&name=device"
    Path("host.json").write_text(json.dumps(
        {"url": worker_url, "token": token, "port": port, "layers": list(layers),
         "tls": tls, "urls": links, "workers": workers}, indent=2) + "\n")
    print(json.dumps({"event": "host_ready", "urls": links, "layers": list(layers),
                      "workers": workers, "worker_page": worker_url, "tls": tls,
                      "home_page": f"{links[0]}/?token={token}"}),
          flush=True)

    if plan in ("auto", "throughput") and chat:
        from .fleet import Fleet

        state.fleet = Fleet(state, model_path, cfg, token, min_workers=workers,
                            light_path=os.environ.get("NODATACENTERSJUSTFRIENDS_LIGHT") or None,
                            mac_max_layers=mac_max_layers, desktop_budget_mb=desktop_budget_mb,
                            budgets=budgets, grace=grace, settle=settle, load_idle=load_idle,
                            bits=bits, objective=plan)
        print(json.dumps({"event": "waiting_for_workers", "need": workers, "open": worker_url,
                          "note": "at least this many; more may join at any time"}), flush=True)
        try:
            state.fleet.run()
        except KeyboardInterrupt:
            return 0
        finally:
            state.done.set()
        return 0

    if phone_layers <= 0:
        phone_layers = min(cfg.layers - 4, 8 * workers)
    # Wait for the devices, send each its layers, and collect every reply. A
    # device that drops or fails while loading is removed and the host waits for
    # it (or another device) to join instead of giving up on the whole run. With
    # the auto-reconnecting worker page that needs no one to touch the phone.
    while True:
        print(json.dumps({"event": "waiting_for_workers", "need": workers,
                          "open": worker_url}), flush=True)
        if not state.wait_for(workers, timeout=3600):
            print(json.dumps({"event": "check_failed", "error": "not enough workers"}),
                  flush=True)
            return 1
        names = list(state.workers)[:workers]
        if plan == "auto":
            measured, lost = probe_workers(state, names, cfg, token, desktop_budget_mb, budgets)
            if lost:
                for name in lost:
                    conn = state.workers.pop(name, None)
                    try:
                        if conn is not None:
                            conn.sock.close()
                    except OSError:
                        pass
                print(json.dumps({"event": "worker_lost_during_load", "workers": lost,
                                  "note": "lost while measuring; waiting"}), flush=True)
                continue
            from .planner import PlanError

            try:
                names, ranges, local_start = auto_plan(model_path, cfg, names, measured,
                                                       mac_max_layers)
            except PlanError as exc:
                print(json.dumps({"event": "plan_failed", "error": str(exc),
                                  "hint": "add devices, or raise --mac-max-layers"}),
                      flush=True)
                return 1
        else:
            ranges = assign_ranges(names, phone_layers, cfg.layers)
            names = match_saved(names, ranges, state.have, Path(model_path).name)
            local_start = ranges[-1][1] if ranges else 0
        if local_start >= cfg.layers:
            print(json.dumps({"event": "check_failed",
                              "error": "the phones would run every layer; reduce "
                                       "--phone-layers"}), flush=True)
            return 1
        conns = {n: state.workers.get(n) for n in names}
        failed = load_workers(state, names, ranges, token, Path(model_path).name)
        if not failed:
            break
        for name in failed:
            conn = conns.get(name)
            # A reconnecting device may already hold this name on a new
            # connection; only drop the connection that actually failed.
            if conn is not None and state.workers.get(name) is conn:
                state.workers.pop(name, None)
            try:
                if conn is not None:
                    conn.sock.close()
            except OSError:
                pass
        print(json.dumps({"event": "worker_lost_during_load", "workers": failed,
                          "note": "waiting for the device to reconnect"}), flush=True)

    from .coordinator import Coordinator
    from .qwen3 import BlockRunner, load_blocks

    import torch

    stages = []
    for name, span in zip(names, ranges):
        stages.append(WSStage(name, state.workers[name], span))
    if generate:
        blocks = load_blocks(model_path, cfg, local_start, cfg.layers, dtype=torch.float32)
    else:
        from .gpucheck import dequantized_blocks

        local_device = "mps" if torch.backends.mps.is_available() else "cpu"
        local_dtype = mac_dtype(cfg, cfg.layers - local_start, local_device)
        blocks = dequantized_blocks(model_path, local_start, cfg.layers, dtype=local_dtype,
                                    device=local_device)
    local_device = "mps" if torch.backends.mps.is_available() else "cpu"
    if generate:
        local_dtype = torch.float32
    print(json.dumps({"event": "mac_stage", "layers": cfg.layers - local_start,
                      "dtype": str(local_dtype).replace("torch.", "")}), flush=True)
    stages.append(LocalStage(BlockRunner(cfg, blocks, local_start,
                                         device=local_device, dtype=local_dtype),
                             (local_start, cfg.layers)))
    del blocks   # BlockRunner holds the tensors; drop the list's references
    print(json.dumps({"event": "local_device", "device": local_device,
                      "layers": [local_start, cfg.layers]}), flush=True)
    pipeline = HostPipeline(stages, cfg)
    for stage in stages:
        if isinstance(stage, WSStage):
            stage.on_lost = state.mark_vacant
    state.pipeline = pipeline
    state.model_id = Path(model_path).name
    print(json.dumps({"event": "pipeline", "stages": [
        {"name": s.name, "layers": list(s.layers)} for s in pipeline.stages]}), flush=True)

    try:
        if chat:
            from .coordinator import Coordinator as _Coord

            state.coordinator = _Coord(model_path, pipeline, device=local_device,
                                       dtype=torch.float32)
            print(json.dumps({"event": "chat_ready", "url": f"{links[0]}/",
                              "stages": [{"name": st.name, "layers": list(st.layers)}
                                         for st in pipeline.stages]}), flush=True)
            try:
                while True:
                    threading.Event().wait(1.0)
            except KeyboardInterrupt:
                return 0

        if generate:
            coordinator = Coordinator(model_path, pipeline, device=local_device,
                                      dtype=torch.float32)
            result = coordinator.generate(prompt, max_tokens=max_tokens, temperature=0.0,
                                          on_token=lambda _t, text: print(text, end="",
                                                                          flush=True))
            print(flush=True)
            report = result.to_dict()
            Path("evidence").mkdir(exist_ok=True)
            Path("evidence/host-generate.json").write_text(
                json.dumps(report, indent=2) + "\n")
            print(json.dumps({"event": "generated", "text": result.text,
                              "tokens_per_second": report.get("tokens_per_second"),
                              "stages": [s.stats() for s in pipeline.stages]}), flush=True)
            return 0

        # parity: one activation through every stage, compared with torch
        from .gpucheck import case_vector, compare

        import numpy as np

        vector = torch.from_numpy(
            np.tile(case_vector(cfg.hidden), (rows, 1)).copy())
        import time

        begin = time.perf_counter()
        hidden = pipeline.forward("probe", 0, vector)
        total_ms = (time.perf_counter() - begin) * 1000.0
        got = hidden.numpy().reshape(-1)
        report = compare(model_path, 0, cfg.layers, got, rows=rows)
        report["per_stage_ms"] = {s.name: round(s.last_ms, 2) for s in pipeline.stages}
        report["total_ms"] = round(total_ms, 2)
        report["transport"] = "websocket+in-process"
        Path("evidence").mkdir(exist_ok=True)
        Path("evidence/wire-parity.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"event": "wire_parity", "report": report}), flush=True)
        ok = report["quantized"]["relative_l2"] < 1e-3
        print(json.dumps({"event": "check_done", "ok": ok,
                          "note": "staying up so the devices keep their connection; "
                                  "reload a device page to re-run, Ctrl-C to stop"}),
              flush=True)
        try:
            while True:
                threading.Event().wait(1.0)
        except KeyboardInterrupt:
            return 0
        return 0 if ok else 1
    finally:
        state.done.set()


class _Spec:
    """What Coordinator.describe() reads off a stage (`spec.name`)."""

    def __init__(self, name: str):
        self.name = name
        self.latency_ms = 0.0
        self.model_id = "browser"


def mac_dtype(cfg, layers: int, device: str):
    """fp32 keeps small models bit-comparable to the Mac-only reference; a share
    whose fp32 weights would pass ~6 GB runs in fp16 on the Mac GPU instead."""
    import torch

    per_layer = _layer_params(cfg)
    if device == "mps" and per_layer * layers * 4 > 6 * 1024 ** 3:
        return torch.float16
    return torch.float32


def word_timeline(pipeline, ms_per_word: float) -> dict:
    """Average time per generated word, stage by stage (reset before a prompt).
    device_ms = the device's own compute; hop_ms = network + framing + page
    handling on that hop; outside_ms = the rest of the word (output head,
    sampling, host overhead)."""
    stages, inside = [], 0.0
    for st in pipeline.stages:
        n, dev, wall = getattr(st, "timeline", (0, 0.0, 0.0))
        if not n:
            continue
        pq = getattr(st, "page_split", None)
        entry = {"name": st.name, "layers": list(st.layers),
                 "device_ms": round(dev / n, 1), "hop_ms": round((wall - dev) / n, 1)}
        if pq:     # hop = page queue + page unpack/pack + network/host (the rest)
            entry.update(page_queue_ms=round(pq[0] / n, 1), page_pack_ms=round(pq[1] / n, 1))
        stages.append(entry)
        inside += wall / n
    return {"ms_per_word": ms_per_word, "stages": stages,
            "outside_ms": round(ms_per_word - inside, 1) if ms_per_word else None}


def _token_timing(result) -> dict:
    """Where a decode step's time goes: device compute vs everything else.

    roundtrip_ms is the host's wall time for one token through every stage;
    stage_ms is each stage's own compute (devices report it themselves). The gap
    is network legs + framing + host overhead.
    """
    steps = [t for t in result.trace if "roundtrip_ms" in t]
    if not steps:
        return {}
    n = len(steps)
    wall = sum(t["roundtrip_ms"] for t in steps) / n
    per_stage = [sum(t["stage_ms"][i] for t in steps) / n
                 for i in range(len(steps[0]["stage_ms"]))]
    compute = sum(per_stage)
    return {"tokens": n, "ms_per_token": round(wall, 1),
            "stage_compute_ms": [round(v, 1) for v in per_stage],
            "compute_ms": round(compute, 1), "network_and_overhead_ms": round(wall - compute, 1),
            "tok_per_s": round(1000.0 / wall, 1) if wall else None,
            "prefill_ms": round(result.prefill_ms, 1)}


def _layer_params(cfg) -> int:
    attn = (cfg.hidden * (cfg.heads * cfg.head_dim) * 2
            + cfg.hidden * (cfg.kv_heads * cfg.head_dim) * 2)
    if getattr(cfg, "experts", 0):       # every expert is held, even if 8 run per word
        return attn + cfg.experts * 3 * cfg.hidden * cfg.moe_intermediate + cfg.hidden * cfg.experts
    return attn + cfg.hidden * cfg.intermediate * 3


def probe_workers(state, names, cfg, token, desktop_budget_mb=0, budgets=None):
    """Ask every device to time one layer of this model; also measure its round
    trip. Returns ({name: {ms_per_layer, budget_mb, round_trip_ms}}, lost)."""
    import time

    from .protocol import ProtocolError, recv_frame, send_frame
    from .wsproto import WSError

    lost_errors = (OSError, ConnectionError, ProtocolError, WSError, ValueError)
    sent, measured, lost = {}, {}, []
    for name in names:
        try:
            send_frame(state.workers[name].sock,
                       {"op": "probe", "id": 0, "token": token, "hidden": cfg.hidden,
                        "heads": cfg.heads, "kv_heads": cfg.kv_heads,
                        "head_dim": cfg.head_dim, "intermediate": cfg.intermediate,
                        # laptops/desktops: how much of the page's memory may hold layers
                        "desktop_budget_mb": desktop_budget_mb or None,
                        "budgets": budgets or None})
            sent[name] = time.perf_counter()
        except lost_errors:
            lost.append(name)
    for name in names:
        if name in lost:
            continue
        try:
            reply, _ = recv_frame(state.workers[name].sock)
            while reply.get("op") in ("progress", "tick"):
                reply, _ = recv_frame(state.workers[name].sock)
        except lost_errors:
            lost.append(name)
            continue
        if not reply.get("ok"):
            # The device is connected but can't compute (e.g. no WebGPU in this
            # browser). Keep it as a standby with no memory so the planner gives
            # it 0 layers; dropping it would just make it reconnect and fail
            # again forever.
            print(json.dumps({"event": "probe_failed", "name": name,
                              "error": reply.get("error"),
                              "note": "kept as standby, 0 layers"}), flush=True)
            measured[name] = {"ms_per_layer": 1e6, "budget_mb": 0.0,
                              "round_trip_ms": 0.0, "kind": "no-gpu"}
            continue
        # Round trip: best of 5 tiny pings, one device at a time (the probes
        # ran in parallel, so their wall time is not a round trip).
        rtt = None
        try:
            pings = []
            for _ in range(5):
                begin = time.perf_counter()
                send_frame(state.workers[name].sock, {"op": "ping", "id": 0, "token": token})
                pong, _ = recv_frame(state.workers[name].sock)
                while pong.get("op") in ("progress", "tick"):
                    pong, _ = recv_frame(state.workers[name].sock)
                pings.append((time.perf_counter() - begin) * 1000.0)
            rtt = min(pings)
        except lost_errors:
            lost.append(name)
            continue
        # + ~2 ms the device spends encoding/submitting its GPU work per pass
        rtt += 2.0
        measured[name] = {"ms_per_layer": float(reply["ms_per_layer"]),
                          "budget_mb": float(reply.get("budget_mb", 700)),
                          "round_trip_ms": round(rtt, 1), "kind": reply.get("kind")}
        print(json.dumps({"event": "device_measured", "name": name, **measured[name]}),
              flush=True)
    return measured, lost


_MAC_MS_CACHE: dict = {}


# --mac-int8: layers beyond what fits in float16 are kept as int8 (half the
# memory, ~2x slower per layer); the rest stay float16 at full speed. Set once
# by serve_host.
SCOUT_POOL_TIMEOUT_S = 30.0   # one Scout-pool step (prompt or word) must come back within this
MAC_WEIGHTS = {"int8": False, "format": "int8"}   # overflow format: int8 or q4


def _overflow_ratio() -> float:
    """Memory of one overflow layer relative to a float16 one."""
    return 0.5 if MAC_WEIGHTS["format"] == "int8" else (0.5 + 4 / 64) / 2


def mac_int8_count(cfg, layers: int, dtype) -> int:
    """How many of the Mac's `layers` must be int8 so the share fits memory."""
    if not MAC_WEIGHTS["int8"]:
        return 0
    if MAC_WEIGHTS["format"] == "q4":
        return layers        # Q4 is faster than float16 on the Mac GPU and ~1/4 the memory
    MAC_WEIGHTS["int8"] = False
    try:
        fp16_fit = mac_layer_budget(cfg, dtype)
    finally:
        MAC_WEIGHTS["int8"] = True
    # (layers - k) float16 + k overflow layers (ratio r of a float16 one) <= fp16_fit
    r = _overflow_ratio()
    import math

    return max(0, min(layers, math.ceil((layers - fp16_fit) / (1 - r))))


def mac_ms_per_layer(model_path: str, cfg, device: str, dtype) -> float:
    from .qwen3 import GPU_LOCK
    with GPU_LOCK:                       # times real work on the Mac GPU: never beside Scout
        return _mac_ms_per_layer(model_path, cfg, device, dtype)


def _mac_ms_per_layer(model_path: str, cfg, device: str, dtype) -> float:
    """Time two of the model's layers on this Mac (once per model/dtype)."""
    import time

    import torch

    key = (model_path, device, str(dtype))
    if key in _MAC_MS_CACHE:
        return _MAC_MS_CACHE[key]
    from .gpucheck import dequantized_blocks
    from .qwen3 import BlockRunner

    blocks = dequantized_blocks(model_path, 0, 2, dtype=dtype, device=device)
    runner = BlockRunner(cfg, blocks, 0, device=device, dtype=dtype)
    del blocks
    x = torch.randn(1, cfg.hidden)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    for i in range(4):                     # warm up: first runs compile GPU kernels
        runner.forward("probe", i, x)
    sync()
    runner.reset("probe")
    times = []
    for i in range(9):                     # median of individually timed passes
        begin = time.perf_counter()
        runner.forward("probe", i, x)
        sync()
        times.append((time.perf_counter() - begin) * 1000.0 / 2)
    ms = sorted(times)[len(times) // 2]
    runner.reset("probe")
    del runner
    if device == "mps":
        torch.mps.empty_cache()
    _MAC_MS_CACHE[key] = ms
    return ms


_HAVE_REF: dict = {}


def state_have() -> dict:
    return _HAVE_REF.get("have", {})


def match_saved_same_size(names, ranges, have, model_id):
    out = list(names)
    for i, (start, end) in enumerate(ranges):
        want = f"{model_id}:{start}-{end}"
        if want in have.get(out[i], ()):
            continue
        for j in range(len(out)):
            if j != i and (ranges[j][1] - ranges[j][0]) == (end - start) \
                    and want in have.get(out[j], ()):
                out[i], out[j] = out[j], out[i]
                break
    return out


def mac_layer_budget(cfg, dtype) -> int:
    """Layers the Mac can hold next to the embed + head, leaving headroom."""
    import subprocess

    import torch

    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                               text=True).stdout.strip() or 16 * 1024 ** 3)
    # bfloat16 embed + transposed head (one tensor when tied), plus the float32
    # block the logits are computed from (see Coordinator.logits)
    tied = getattr(cfg, "tie_embeddings", False)
    edges = cfg.vocab * cfg.hidden * 2 * (1 if tied else 2) + cfg.hidden * 8192 * 4
    per_layer = _layer_params(cfg) * (2 * _overflow_ratio() if MAC_WEIGHTS["int8"] else
                                      2 if dtype == torch.float16 else 4)
    room = total * 0.72 - edges - 1024 ** 3
    # measure, don't assume (11-21): what is actually free above the watchdog
    # line, less room for cutting one layer for a device at a time
    from . import memguard
    head = memguard.headroom_bytes()
    if head is not None:
        cut = 5 * _layer_params(cfg) * 0.5625          # cutting one 4-bit layer peaks ~4.8x its size
        room = min(room, head - edges - cut)
    n = max(1, int(room // per_layer))
    print(json.dumps({"event": "mac_memory_check", "layers_fit": n, "per_layer_mb": round(per_layer / 2 ** 20),
                      "headroom_mb": None if head is None else head // 2 ** 20}), flush=True)
    return n


def auto_plan(model_path, cfg, order, measured, mac_max_layers=0):
    """Speed-aware placement (see mesh.planner). Returns (names, ranges, local_start)."""
    import torch

    from .planner import Device, plan_latency, ranges_from_plan

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = mac_dtype(cfg, cfg.layers, device)
    mac_ms = mac_ms_per_layer(model_path, cfg, device, dtype)
    fit = mac_layer_budget(cfg, dtype)
    mac_cap = min(mac_max_layers, fit) if mac_max_layers else fit   # a set cap never overrides what fits
    layer_bytes = _layer_params(cfg) + 4 * (cfg.heads * cfg.head_dim * 2 + cfg.hidden * 2
                                            + cfg.kv_heads * cfg.head_dim * 2
                                            + cfg.intermediate * 2)
    devices = [Device(n, measured[n]["ms_per_layer"],
                      int(measured[n]["budget_mb"] * 1e6 // layer_bytes),
                      measured[n]["round_trip_ms"]) for n in order if n in measured]
    plan = plan_latency(devices, cfg.layers, mac_ms, min(mac_cap, cfg.layers))
    order = [d.name for d in devices]
    names, ranges, local_start = ranges_from_plan(plan, order)
    # Devices that got the same number of layers can trade ranges: hand each the
    # range it already has saved so nobody re-downloads (seen 2026-11-16: both
    # re-downloaded 303 MB because they joined in the other order).
    names = match_saved_same_size(names, ranges, state_have(), Path(model_path).name)
    # Fixed per-token cost on the Mac that no placement changes: the fp32 output
    # head (vocab x hidden) read once per token, estimated from the Mac's own
    # measured speed on a layer.
    mac_layer_bytes = _layer_params(cfg) * (2 if dtype == torch.float16 else 4)
    head_ms = (cfg.vocab * cfg.hidden * 4) / (mac_layer_bytes / max(mac_ms, 1e-3))
    predicted = plan["ms_per_token"] + head_ms
    print(json.dumps({"event": "plan", "mac_ms_per_layer": round(mac_ms, 2),
                      "mac_max_layers": mac_cap, "mac_layers": plan["mac_layers"],
                      "devices": {d.name: {"layers": plan["layers"][d.name],
                                           "ms_per_layer": d.ms_per_layer,
                                           "max_layers": d.max_layers,
                                           "round_trip_ms": d.round_trip_ms}
                                  for d in devices},
                      "head_ms": round(head_ms, 1),
                      "predicted_ms_per_token": round(predicted, 1)}), flush=True)
    return names, ranges, local_start


def load_workers(state, names, ranges, token, model_id) -> list[str]:
    """Send every device its layer range, then collect the replies.

    All assignments go out before any reply is read, so the devices download and
    build their layers at the same time. Returns the names of devices that
    dropped or refused; every forward must wait until this returns [].
    """
    from .protocol import ProtocolError, recv_frame, send_frame
    from .wsproto import WSError

    lost = (OSError, ConnectionError, ProtocolError, WSError, ValueError)
    failed: list[str] = []
    for name, span in zip(names, ranges):
        try:
            send_frame(state.workers[name].sock,
                       {"op": "hello", "proto": 1, "token": token, "name": name,
                        "model": model_id, "start": span[0], "end": span[1],
                        "session": "probe"})
        except lost as exc:
            print(json.dumps({"event": "worker_failed", "name": name,
                              "error": f"{type(exc).__name__}: {exc}"}), flush=True)
            failed.append(name)
    for name, span in zip(names, ranges):
        if name in failed:
            continue
        try:
            # Devices send {"op": "progress"} every few seconds while they
            # download and load; anything else is the hello reply.
            last_logged = 0.0
            while True:
                reply, _ = recv_frame(state.workers[name].sock)
                if reply.get("op") not in ("progress", "tick"):
                    break
                import time as _time
                if _time.time() - last_logged > 15:
                    last_logged = _time.time()
                    got, total = reply.get("got", 0), reply.get("total", 0)
                    print(json.dumps({"event": "worker_loading", "name": name,
                                      "mb": round(got / 1e6), "of_mb": round(total / 1e6)}),
                          flush=True)
        except lost as exc:
            print(json.dumps({"event": "worker_failed", "name": name,
                              "error": f"{type(exc).__name__}: {exc}"}), flush=True)
            failed.append(name)
            continue
        print(json.dumps({"event": "worker_hello", "name": name, "reply": reply}),
              flush=True)
        if not reply.get("ok"):
            failed.append(name)
    return failed


WAN = {"ms": 0.0}      # added one-way delay per network leg (internet emulation)


class WSStage:
    """One remote browser worker, driven over its WebSocket connection.

    Every request carries an `id` and every reply echoes it. Without that, a late
    reply (a reset ack, a previous token) can be read as the answer to the next
    request — which is exactly how a second prompt used to hang.
    """

    spec = None

    def __init__(self, name: str, conn, layers: tuple[int, int]):
        self.name = name
        self.conn = conn
        self.layers = layers
        self.last_ms = 0.0
        self.spec = _Spec(name)
        self._id = 0
        self._lock = threading.Lock()        # one request at a time
        self.send_lock = threading.Lock()    # one frame on the socket at a time
        self._reader = None
        self._closed = False
        self.on_lost = None   # set by the host: frees the seat so the device can rejoin

    def _lost(self, why: str) -> None:
        """The device is gone (socket died or it stopped answering)."""
        if self._closed and self._reader is None:
            return
        self._closed = True
        for event in list(getattr(self, "_events", {}).values()):
            event.set()
        try:
            self.conn.sock.close()
        except OSError:
            pass
        print(json.dumps({"event": "worker_lost", "worker": self.name, "why": why}),
              flush=True)
        if self.on_lost is not None:
            self.on_lost(self)

    def rebind(self, conn) -> None:
        """A device rejoined this seat: same layers, new connection, fresh reader."""
        with self._lock:
            self.conn = conn
            self._reader = None
            self._closed = False
            self._pending = {}
            self._events = {}

    def _ensure_reader(self) -> None:
        """One thread owns the socket and files replies by request id.

        Reading on demand (read until the id matches) loses replies the moment
        anything is in flight on another code path: the frame is consumed here and
        the waiter times out even though the device answered.
        """
        if getattr(self, "_reader", None) is not None:
            return
        from .protocol import recv_frame

        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._pending: dict[int, tuple] = {}
        self._events: dict[int, threading.Event] = {}
        self._reader.start()

        def _noop():
            return None

        self._recv = recv_frame
        _noop()

    def _read_loop(self) -> None:
        from .protocol import recv_frame

        conn = self.conn
        while True:
            try:
                reply, payload = recv_frame(conn.sock)
            except Exception as exc:  # noqa: BLE001 - socket gone; waiters time out
                import traceback

                traceback.print_exc()
                print(json.dumps({"event": "reader_exit", "worker": self.name,
                                  "error": str(exc)}), flush=True)
                if conn is self.conn:          # not an old socket after a rebind
                    self._reader = None
                    self._lost(f"connection closed: {exc}")
                return
            now = __import__("time").time()
            if reply.get("op") == "progress":
                # only bytes that moved count as signs of life: a page stuck after
                # its download kept sending the same numbers (11-17, iPad)
                got = reply.get("got", 0)
                if got != getattr(self, "_progress_got", None):
                    self._progress_got = got
                    self.last_seen = now
                # kept for the app: how far this device's layer download is (11-21:
                # Home said nothing while the crew loaded for minutes)
                total = reply.get("total", 0)
                if total:
                    first = getattr(self, "load_progress", None)
                    if not first or got < first.get("got", 0):
                        first = {"got0": got, "t0": now}
                    self.load_progress = {"got": got, "total": total, "t": now,
                                          "got0": first.get("got0", got), "t0": first.get("t0", now)}
                continue
            self.last_seen = now
            if reply.get("op") == "tick":
                continue               # radio keep-awake, not a reply
            print(json.dumps({"event": "reader_frame", "worker": self.name,
                              "id": reply.get("id"), "op": reply.get("op"),
                              "bytes": len(payload)}), flush=True)
            self._pending[reply.get("id")] = (reply, payload)
            self.__dict__.setdefault("_arrived", {})[reply.get("id")] = __import__("time").perf_counter()
            event = self._events.get(reply.get("id"))
            if event is not None:
                event.set()

    def _call(self, header: dict, blob: bytes = b"", timeout: float = 180.0,
              idle: float | None = None):
        """Send one request and wait for its reply. `idle`: also give up when the
        device sends nothing at all (not even progress/tick frames) for that long,
        so a frozen page fails in seconds instead of after `timeout`."""
        import time as _time

        from .protocol import send_frame

        if self._closed:
            raise ConnectionError(f"{self.name} is reconnecting")
        self._ensure_reader()
        with self._lock:
            self._id += 1
            request_id = self._id
            event = threading.Event()
            self._events[request_id] = event
            self.last_seen = _time.time()
            with self.send_lock:
                send_frame(self.conn.sock, dict(header, id=request_id), blob)
            deadline = _time.time() + timeout
            answered = False
            while True:
                if event.wait(0.5):
                    answered = True
                    break
                now = _time.time()
                if now > deadline or (idle and now - self.last_seen > idle):
                    break
            if not answered:
                self._events.pop(request_id, None)
                # A silent device is treated as gone, so its page reconnects and
                # takes the seat back instead of the host waiting on it forever.
                threading.Thread(target=self._lost, args=("no answer",),
                                 daemon=True).start()
                raise ConnectionError(
                    f"{self.name} did not answer request {request_id} within "
                    f"{timeout:.0f}s. Check that its tab is in the foreground.")
            self._events.pop(request_id, None)
            if request_id not in self._pending:
                raise ConnectionError(f"{self.name} disconnected mid-request")
            reply, payload = self._pending.pop(request_id)
            if not reply.get("ok", True):
                raise RuntimeError(f"{self.name}: {reply.get('error')}")
            return reply, payload

    # -- pipelined use (mesh/stream.py): send now, collect the reply later ----
    def submit(self, session: str, start: int, x, pool: str | None = None) -> int:
        """Sends one forward request without waiting; returns its id."""
        import time as _t

        from .protocol import send_frame

        if self._closed:
            raise ConnectionError(f"{self.name} is reconnecting")
        self._ensure_reader()
        rows, hidden = x.shape
        frame = {"op": "forward", "session": session, "start_pos": int(start),
                 "n": int(rows), "hidden": int(hidden), "wire": "f16"}
        if pool:
            frame["pool"] = pool
        payload = x.detach().cpu().numpy().astype("<f2").tobytes()
        with self._lock:                  # ids and frames in order
            self._id += 1
            rid = self._id
            self._events[rid] = threading.Event()
            self.last_seen = _t.time()
            with self.send_lock:
                send_frame(self.conn.sock, dict(frame, id=rid), payload)
        self.__dict__.setdefault("_shape", {})[rid] = (rows, hidden)
        return rid

    def collect(self, rid: int, timeout: float = 60.0):
        """Waits for a submitted request: (output tensor, device ms, arrival time)."""
        import time as _t

        import numpy as np

        event = self._events.get(rid)
        deadline = _t.time() + timeout
        while event is not None and not event.wait(0.5):
            if self._closed or _t.time() > deadline:
                self._events.pop(rid, None)
                if not self._closed:
                    threading.Thread(target=self._lost, args=("no answer",), daemon=True).start()
                raise ConnectionError(f"{self.name} did not answer request {rid}")
        self._events.pop(rid, None)
        if rid not in self._pending:
            raise ConnectionError(f"{self.name} disconnected mid-request")
        reply, blob = self._pending.pop(rid)
        arrived = self.__dict__.get("_arrived", {}).pop(rid, _t.perf_counter())
        rows, hidden = self._shape.pop(rid)
        if not reply.get("ok", True):
            raise RuntimeError(f"{self.name}: {reply.get('error')}")
        out = np.frombuffer(blob, dtype="<f2" if reply.get("wire") == "f16" else "<f4").astype("<f4")
        if out.size != rows * hidden:
            raise RuntimeError(f"{self.name}: expected {rows*hidden} values, got {out.size}")
        self.last_ms = float(reply.get("ms", 0.0))
        return (__import__("torch").from_numpy(out.reshape(rows, hidden).copy()),
                self.last_ms, arrived)

    def forward(self, session: str, start: int, x, pool: str | None = None):
        import numpy as np

        if WAN["ms"]:                     # internet emulation: request leg
            __import__("time").sleep(WAN["ms"] / 1000.0)
        rows, hidden = x.shape
        # float16 on the wire: half the bytes per hop (devices answer in kind)
        frame = {"op": "forward", "session": session, "start_pos": int(start),
                 "n": int(rows), "hidden": int(hidden), "wire": "f16"}
        if pool:                          # which of the device's engines (crew / Scout's pool)
            frame["pool"] = pool
        import time as _t

        t0 = _t.perf_counter()
        payload = x.detach().cpu().numpy().astype("<f2").tobytes()
        t1 = _t.perf_counter()
        # Scout's pool answers people who are waiting on it: a phone that goes
        # quiet (locked, killed by iOS) fails in 30 s and the Mac's Scout takes over
        # (11-21: a dropped pool phone left an answer 'thinking' for minutes)
        reply, blob = self._call(frame, payload, **({"timeout": SCOUT_POOL_TIMEOUT_S} if pool == "scout" else {}))
        t2 = _t.perf_counter()
        self.last_ms = float(reply.get("ms", 0.0))
        # verified useful work: forwards this device answered (friends eligibility)
        self.forwards_ok = getattr(self, "forwards_ok", 0) + 1
        # host-side view of this hop: prep (tensor -> bytes) and call wall time;
        # wall - device ms = network + framing + page handling
        self.last_prep_ms = (t1 - t0) * 1000.0
        self.last_wall_ms = (t2 - t1) * 1000.0
        if rows == 1:                     # one word: feeds the per-word timeline
            tl = self.__dict__.setdefault("timeline", [0, 0.0, 0.0])
            tl[0] += 1
            tl[1] += self.last_ms
            tl[2] += self.last_wall_ms
            pq = self.__dict__.setdefault("page_split", [0.0, 0.0])
            pq[0] += float(reply.get("q_ms", 0.0))
            pq[1] += float(reply.get("page_ms", 0.0))
        out = np.frombuffer(blob, dtype="<f2" if reply.get("wire") == "f16" else "<f4").astype("<f4")
        if out.size != rows * hidden:
            raise RuntimeError(f"{self.name}: expected {rows*hidden} values, got {out.size}")
        if WAN["ms"]:                     # reply leg
            __import__("time").sleep(WAN["ms"] / 1000.0)
        return __import__("torch").from_numpy(out.reshape(rows, hidden).copy())

    def forward_multi(self, items, x, pool: str | None = None):
        """Batched decode (11-25 Deep Brief): row i is the next token of conversation
        items[i] = (session, position). ONE frame per hop carries every row, and a page
        that can batch runs them in one pass (each row attends to its own conversation).
        A page without forward_multi (older cached code) gets one forward per row."""
        import numpy as np

        if not getattr(self, "multi_scout" if pool == "scout" else "multi", False):
            import torch
            return torch.cat([self.forward(s, p, x[i:i + 1], pool=pool)
                              for i, (s, p) in enumerate(items)], 0)
        rows, hidden = x.shape
        frame = {"op": "forward_multi", "n": int(rows), "hidden": int(hidden), "wire": "f16",
                 "items": [{"session": s, "start_pos": int(p)} for s, p in items]}
        if pool:
            frame["pool"] = pool
        import time as _t

        if WAN["ms"]:
            _t.sleep(WAN["ms"] / 1000.0)
        t0 = _t.perf_counter()
        payload = x.detach().cpu().numpy().astype("<f2").tobytes()
        t1 = _t.perf_counter()
        reply, blob = self._call(frame, payload, **({"timeout": SCOUT_POOL_TIMEOUT_S} if pool == "scout" else {}))
        t2 = _t.perf_counter()
        self.last_ms = float(reply.get("ms", 0.0))
        self.forwards_ok = getattr(self, "forwards_ok", 0) + 1
        self.last_prep_ms = (t1 - t0) * 1000.0
        self.last_wall_ms = (t2 - t1) * 1000.0
        bt = self.__dict__.setdefault("batch_timeline", [0, 0, 0.0, 0.0])   # frames, rows, ms, wall
        bt[0] += 1
        bt[1] += rows
        bt[2] += self.last_ms
        bt[3] += self.last_wall_ms
        out = np.frombuffer(blob, dtype="<f2" if reply.get("wire") == "f16" else "<f4").astype("<f4")
        if out.size != rows * hidden:
            raise RuntimeError(f"{self.name}: expected {rows*hidden} values, got {out.size}")
        if WAN["ms"]:
            _t.sleep(WAN["ms"] / 1000.0)
        return __import__("torch").from_numpy(out.reshape(rows, hidden).copy())

    def reset(self, session: str, pool: str | None = None) -> None:
        self._call({"op": "reset", "session": session, **({"pool": pool} if pool else {})})

    def truncate(self, session: str, keep: int, pool: str | None = None) -> None:
        self._call({"op": "truncate", "session": session, "keep": int(keep), **({"pool": pool} if pool else {})})

    def fork(self, src: str, dst: str, keep: int, pool: str | None = None) -> None:
        """Spare lane: device copies src's first `keep` positions into dst. Silent
        (no reply); it sits in line behind earlier forwards on the socket."""
        from .protocol import send_frame

        if self._closed:
            raise ConnectionError(f"{self.name} is reconnecting")
        with self._lock:
            self._id += 1
            with self.send_lock:
                send_frame(self.conn.sock, {"op": "fork", "src": src, "dst": dst,
                                            "keep": int(keep), "id": self._id,
                                            **({"pool": pool} if pool else {})}, b"")

    def stats(self) -> dict:
        return {"name": self.name, "layers": list(self.layers), "transport": "websocket",
                "last_ms": self.last_ms,
                "last_wall_ms": round(getattr(self, "last_wall_ms", 0.0), 2),
                "last_prep_ms": round(getattr(self, "last_prep_ms", 0.0), 2)}


class LocalStage:
    """The Mac's own layers, in-process (same shape as WSStage)."""

    spec = None

    def __init__(self, runner, layers: tuple[int, int], name: str = "mac"):
        self.runner = runner
        self.layers = layers
        self.name = name
        self.last_ms = 0.0
        self.spec = _Spec(name)

    def forward(self, session: str, start: int, x):
        import time

        from .qwen3 import GPU_LOCK

        with GPU_LOCK:
            begin = time.perf_counter()
            out = self.runner.forward(session, start, x)
            if out.device.type == "mps":      # GPU work is async: time it for real
                __import__("torch").mps.synchronize()
            self.last_ms = (time.perf_counter() - begin) * 1000.0
            out = out.float().cpu()      # off the GPU inside the lock (see Coordinator.logits)
        if x.shape[0] == 1:
            tl = self.__dict__.setdefault("timeline", [0, 0.0, 0.0])
            tl[0] += 1
            tl[1] += self.last_ms
            tl[2] += self.last_ms
        # The Mac's layers may run in fp16; everything after them is fp32.
        return out

    def forward_multi(self, items, x):
        """One pass for every row (BlockRunner.forward_multi: each row its own KV)."""
        import time

        from .qwen3 import GPU_LOCK

        with GPU_LOCK:
            begin = time.perf_counter()
            if hasattr(self.runner, "forward_multi"):
                out = self.runner.forward_multi(list(items), x)
            else:
                import torch
                out = torch.cat([self.runner.forward(s, p, x[i:i + 1]) for i, (s, p) in enumerate(items)], 0)
            if out.device.type == "mps":
                __import__("torch").mps.synchronize()
            self.last_ms = (time.perf_counter() - begin) * 1000.0
            out = out.float().cpu()
        return out

    def reset(self, session: str) -> None:
        from .qwen3 import GPU_LOCK

        with GPU_LOCK:
            self.runner.reset(session)

    def truncate(self, session: str, keep: int) -> None:
        from .qwen3 import GPU_LOCK

        with GPU_LOCK:
            self.runner.truncate(session, keep)

    def fork(self, src: str, dst: str, keep: int) -> None:
        from .qwen3 import GPU_LOCK

        with GPU_LOCK:
            self.runner.fork(src, dst, keep)

    def stats(self) -> dict:
        return dict(self.runner.stats(), name=self.name, transport="in-process",
                    last_ms=self.last_ms)


class HostPipeline:
    """Ordered stages; the same duck type `Coordinator` expects from Pipeline."""

    verify_every = 0

    def __init__(self, stages, cfg=None):
        self.stages = stages
        self.cfg = cfg

    # Batched decode (11-25, Deep Brief): answers running at once each ask for their
    # next word separately; with `batching` on, single-row calls that arrive together
    # are merged into ONE forward_multi per stage, so one trip down the device chain
    # carries the whole wave. Groups form on their own: while one group is in a stage,
    # the next gathers behind it, so every stage stays busy (pipeline fill).
    batching = False
    BATCH_WAIT_S = 0.015       # how long a gathering group waits for a decoding answer's next word
    MAX_BATCH = 8              # rows per frame (device pages batch up to 8 per pass)
    # groups in flight; 0 = one per stage. NODATACENTERSJUSTFRIENDS_BATCH_GROUPS=1 = one big group
    # (fewest trips); more groups keep more devices busy at once. Measure both live.
    BATCH_GROUPS = int(os.environ.get("NODATACENTERSJUSTFRIENDS_BATCH_GROUPS", "0") or 0)

    def forward(self, session: str, start: int, x):
        if self.batching and x.shape[0] == 1 and len(self.stages) > 0:
            return self._coalesce(session, start, x)
        for stage in self.stages:
            x = stage.forward(session, start, x)
        return x

    def forward_multi(self, items, x):
        for stage in self.stages:
            if hasattr(stage, "forward_multi"):
                x = stage.forward_multi(items, x)
            else:
                import torch
                x = torch.cat([stage.forward(s, p, x[i:i + 1]) for i, (s, p) in enumerate(items)], 0)
        return x

    head_fn = None             # set by the Coordinator: hidden rows -> logits rows (batched)

    def forward_with_logits(self, session: str, start: int, x):
        """Batched decode step: (hidden, logits of its last row or None)."""
        if not (self.batching and x.shape[0] == 1 and self.stages):
            return self.forward(session, start, x), None
        me = self._coalesce(session, start, x, want_logits=True)
        return me

    def decoding(self, on: bool) -> None:
        """A generation enters/leaves its word-by-word phase (the gatherer waits only
        for answers that are actually decoding and not already in flight)."""
        b = self._batch_state()
        with b["cond"]:
            b["active"] += 1 if on else -1
            b["cond"].notify_all()

    def _batch_state(self):
        b = self.__dict__.get("_batch")
        if b is None:
            b = self.__dict__.setdefault("_batch", {"cond": threading.Condition(), "queue": [],
                                                     "active": 0, "inflight": 0, "gathering": False,
                                                     "groups": 0, "rows": 0, "entry": threading.Lock()})
        return b

    def _coalesce(self, session, start, x, want_logits: bool = False):
        b = self._batch_state()
        # rows leave the GPU here, under its lock: joining MPS rows from several threads
        # crashed Metal on 11-25 ('failed assertion _status < MTLCommandBufferStatusCommitted')
        if x.device.type != "cpu":
            from .qwen3 import GPU_LOCK
            with GPU_LOCK:
                x = x.float().cpu()
        me = {"item": (session, int(start)), "x": x, "done": threading.Event(), "out": None, "err": None}
        with b["cond"]:
            b["queue"].append(me)
            lead = not b["gathering"]          # queue was empty: this row gathers the group
            if lead:
                b["gathering"] = True
            b["cond"].notify_all()
        if lead:
            self._gather_run()
        me["done"].wait()
        if me["err"] is not None:
            raise me["err"]
        if want_logits:
            return me["out"], me.get("logits")
        return me["out"]

    def _gather_run(self) -> None:
        """Gather a group once the FIRST stage is free (rows keep joining while it is
        busy), take up to one group's share, hand any leftovers to the next gatherer
        (who waits for the first stage in turn), then run the group through every
        stage. 11-25: committing groups before the first stage was free let answers
        that started a little apart convoy as groups of one forever."""
        import time as _t

        import torch

        b = self._batch_state()
        entry = b["entry"]
        entry.acquire()
        group, released = [], False
        try:
            deadline = _t.perf_counter() + self.BATCH_WAIT_S
            with b["cond"]:
                # pipeline fill: as many groups as stages, each as big as that allows
                groups = self.BATCH_GROUPS or self._fill_groups()
                share = min(self.MAX_BATCH, -(-max(1, b["active"]) // groups))
                while True:
                    want = min(share, max(1, b["active"] - b["inflight"]))
                    left = deadline - _t.perf_counter()
                    if len(b["queue"]) >= want or left <= 0:
                        break
                    b["cond"].wait(left)
                group = b["queue"][:share]
                del b["queue"][:share]
                b["inflight"] += len(group)
                more = bool(b["queue"])
                b["gathering"] = more
            if more:
                threading.Thread(target=self._gather_run, daemon=True).start()
            items = [g["item"] for g in group]
            y = torch.cat([g["x"] for g in group], 0)
            y = self._stage_rows(self.stages[0], items, y)
            entry.release()                    # the next group may enter the first stage
            released = True
            for stage in self.stages[1:]:
                y = self._stage_rows(stage, items, y)
            # the output head for the whole group in ONE call (11-25 live: four separate
            # head passes on the Mac, one after another, left the PC idle between trips)
            heads = self.head_fn(y) if self.head_fn is not None else None
            for i, g in enumerate(group):
                g["out"] = y[i:i + 1]
                g["logits"] = heads[i] if heads is not None else None
            with b["cond"]:
                b["groups"] += 1
                b["rows"] += len(group)
        except BaseException as exc:  # noqa: BLE001 - every answer in the group sees it
            for g in group:
                g["err"] = exc
        finally:
            if not released:
                entry.release()
            with b["cond"]:
                b["inflight"] -= len(group)
                b["cond"].notify_all()
            for g in group:
                g["done"].set()

    def _fill_groups(self) -> int:
        """Groups worth keeping in flight = total layers / the biggest stage's layers
        (the slowest stage sets the pace; 11-25 live: PC 44 + Mac 4 -> 1 group, since a
        2nd group only kept the tiny Mac stage busy and halved the PC's rows per trip).
        Four equal devices -> 4 groups."""
        spans = [max(0, s.layers[1] - s.layers[0]) for s in self.stages if getattr(s, "layers", None)]
        if not spans or max(spans) == 0:
            return 1
        return max(1, min(len(spans), round(sum(spans) / max(spans))))

    @staticmethod
    def _stage_rows(stage, items, x):
        if len(items) == 1:
            return stage.forward(items[0][0], items[0][1], x)
        if hasattr(stage, "forward_multi"):
            return stage.forward_multi(items, x)
        import torch
        return torch.cat([stage.forward(s, p, x[i:i + 1]) for i, (s, p) in enumerate(items)], 0)

    def batch_stats(self) -> dict:
        b = self._batch_state()
        return {"groups": b["groups"], "rows": b["rows"],
                "rows_per_trip": round(b["rows"] / b["groups"], 2) if b["groups"] else None}

    def reset(self, session: str) -> None:
        for stage in self.stages:
            try:
                stage.reset(session)
            except Exception:  # noqa: BLE001 - a dead phone should not block reset
                pass

    def truncate(self, session: str, keep: int) -> None:
        for stage in self.stages:
            stage.truncate(session, keep)

    def recover(self, suspect=None, wait: float = 45.0) -> list[str]:
        """Wait for dropped devices to take their seats back.

        The worker page reconnects by itself and loads its saved layers, so a
        dropped device is usually back within seconds. Returning its name tells
        the coordinator to rebuild the prompt's KV through the pipeline and carry
        on mid-answer. Returning [] (nothing dropped, or it did not come back in
        time) lets the coordinator surface the real error instead.
        """
        import time

        dropped = [s for s in self.stages if isinstance(s, WSStage) and s._closed]
        if not dropped:
            return []
        names = [s.name for s in dropped]
        print(json.dumps({"event": "recovery_waiting", "workers": names}), flush=True)
        deadline = time.time() + wait
        while time.time() < deadline:
            if not any(s._closed for s in dropped):
                print(json.dumps({"event": "recovered", "workers": names}), flush=True)
                return names
            time.sleep(0.25)
        print(json.dumps({"event": "recovery_timeout", "workers": names}), flush=True)
        return []

    def check_alive(self, timeout: float = 5.0) -> None:
        """Ask every browser stage for its stats with a short deadline.

        Turns "no answer, eventually" into "device gone, now" before a prompt is
        accepted, which is the difference between a hang and an error message.
        """
        for stage in self.stages:
            if isinstance(stage, WSStage):
                stage._call({"op": "stats"}, timeout=timeout)

    def reset_all(self) -> None:
        for stage in self.stages:
            try:
                stage.reset("chat")
            except Exception:  # noqa: BLE001 - a dead phone must not block a prompt
                pass

    def stats(self) -> dict:
        return {"stages": [stage.stats() for stage in self.stages]}


def build_local_stage(model_path: str, cfg, local_start: int):
    """Holds the Mac GPU lock while it loads (11-21: Scout answered on the Mac GPU
    during this load and Metal aborted the host: 'failed assertion _status <
    MTLCommandBufferStatusCommitted'). GPU_LOCK is re-entrant."""
    from .qwen3 import GPU_LOCK
    with GPU_LOCK:
        return _build_local_stage(model_path, cfg, local_start)


def _build_local_stage(model_path: str, cfg, local_start: int):
    """This Mac's own layers [local_start, cfg.layers), on MPS when available."""
    import torch

    from .gpucheck import dequantized_blocks
    from .qwen3 import BlockRunner

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = mac_dtype(cfg, cfg.layers - local_start, device)
    k = mac_int8_count(cfg, cfg.layers - local_start, dtype)
    q4 = MAC_WEIGHTS["format"] == "q4"
    blocks = (dequantized_blocks(model_path, local_start, local_start + k, dtype=dtype,
                                 device=device, int8=not q4, q4mac=q4) if k else []) + \
        dequantized_blocks(model_path, local_start + k, cfg.layers, dtype=dtype, device=device)
    stage = LocalStage(BlockRunner(cfg, blocks, local_start, device=device, dtype=dtype),
                       (local_start, cfg.layers))
    del blocks
    print(json.dumps({"event": "mac_stage", "layers": cfg.layers - local_start,
                      "dtype": str(dtype).replace("torch.", ""), "device": device,
                      "overflow_layers": k, "overflow_format": MAC_WEIGHTS["format"]}),
          flush=True)
    return stage


def match_saved(names: list[str], ranges, have: dict, model_id: str) -> list[str]:
    """Order devices so each gets a layer range it already holds where possible."""
    left = list(names)
    ordered = []
    for start, end in ranges:
        want = f"{model_id}:{start}-{end}"
        pick = next((n for n in left if want in have.get(n, ())), None)
        ordered.append(pick)
        if pick is not None:
            left.remove(pick)
    return [n if n is not None else left.pop(0) for n in ordered]


def assign_ranges(worker_names: list[str], phone_layers: int, total: int):
    """Split the phone-run layers evenly; the Mac keeps the remainder."""
    count = len(worker_names)
    if count == 0:
        return []
    per = max(1, phone_layers // count)
    ranges, cursor = [], 0
    for index, name in enumerate(worker_names):
        end = total if index == count - 1 and phone_layers >= total else cursor + per
        ranges.append((cursor, end))
        cursor = end
    return ranges
