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
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .link import lan_addresses
from .wsproto import WSSocket, handshake

WORKER_PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen Mesh — worker</title>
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
import { workerMain } from '/shader.js';
const el = document.getElementById('log');
const lines = [];
const say = (s, cls) => {
  lines.push(cls ? `<span class="${cls}">${s}</span>` : s);
  el.innerHTML = lines.slice(-14).join('\\n');
};
// Starts by itself and keeps itself connected: if the host restarts or drops
// this device, the page dials back in after a short pause. No taps, no reloads.
let running = false;
const RETRY_MS = 4000;
function go() {
  if (running) return;
  running = true;
  document.getElementById('btn').disabled = true;
  const p = new URLSearchParams(location.search);
  const token = p.get('token') || '';
  const name = p.get('name') || 'browser';
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  let dev = '';
  try {
    dev = localStorage.getItem('qm_dev') || '';
    if (!dev) { dev = Math.random().toString(36).slice(2, 12); localStorage.setItem('qm_dev', dev); }
  } catch (e) { dev = 'p' + Math.random().toString(36).slice(2, 12); }
  const base = `${scheme}://${location.host}/ws?token=${encodeURIComponent(token)}&name=${name}&dev=${dev}`;
  pruneOldSlices().then(savedSlices).then((have) => {
  const wsUrl = base + (have.length ? '&have=' + encodeURIComponent(have.join(',')) : '');
  say('connecting' + (have.length ? ' (saved: ' + have.join(', ') + ')' : ''), 'muted');
  workerMain({ shardUrl: '/shard', wsUrl, onStatus: (s, cls) => say(s, cls) })
    .catch((e) => say('worker stopped: ' + e, 'bad'))
    .then((result) => {
      running = false;
      if (result && result.refused) {
        say('no free seat right now; checking again in 15 s', 'muted');
        setTimeout(go, 15000);
        return;
      }
      say('host gone; reloading as soon as it is back', 'muted');
      waitForHostThenReload();
    });
  });
}
// Saved slices unused for a day are deleted when the page opens; the button
// removes them all. (A page can only clean up while it is open.)
const SLICE_TTL_MS = 24 * 60 * 60 * 1000;
async function pruneOldSlices() {
  try {
    const cache = await caches.open('qwenmesh-shards-v1');
    let used = {};
    try { used = JSON.parse(localStorage.getItem('qm_used') || '{}'); } catch (e) { used = {}; }
    const now = Date.now();
    let removed = 0;
    for (const req of await cache.keys()) {
      const key = new URL(req.url).pathname;
      if (!(key in used)) { used[key] = now; continue; }   // saved before ages were kept
      if (now - used[key] > SLICE_TTL_MS) {
        await cache.delete(req); delete used[key]; removed += 1;
      }
    }
    try { localStorage.setItem('qm_used', JSON.stringify(used)); } catch (e) {}
    if (removed) say('removed ' + removed + ' saved slice(s) unused for a day', 'muted');
  } catch (e) { /* no Cache API here: nothing saved, nothing to prune */ }
}
async function clearSaved() {
  try {
    await caches.delete('qwenmesh-shards-v1');
    try { localStorage.removeItem('qm_used'); } catch (e) {}
    say('all saved layers removed from this device', 'ok');
  } catch (e) { say('could not remove saved layers: ' + e.message, 'bad'); }
}
window.clearSaved = clearSaved;
// Slices this device already holds ("model:start-end"), so the host can hand it
// the same layers again instead of making it download someone else's.
async function savedSlices() {
  try {
    const cache = await caches.open('qwenmesh-shards-v1');
    return (await cache.keys()).map((req) => {
      const m = new URL(req.url).pathname.match(new RegExp('^/shard-cache/([^/]+)/([0-9]+-[0-9]+)/'));
      return m ? decodeURIComponent(m[1]) + ':' + m[2] : null;
    }).filter(Boolean);
  } catch (e) { return []; }
}
window.go = go;
// Reloading (rather than redialling from this page) means a restarted host also
// hands every device its newest page and engine code. Saved layers survive the
// reload, so it costs a checksum, not a download.
function waitForHostThenReload() {
  // Count quick consecutive reloads; if this page keeps failing right after it
  // loads (a broken update, a device that cannot run the layers), wait longer
  // each time instead of reloading every device in a tight loop.
  let fails = 0;
  try {
    const last = +sessionStorage.getItem('qm_last') || 0;
    fails = (Date.now() - last < 60000) ? (+sessionStorage.getItem('qm_fails') || 0) + 1 : 0;
    sessionStorage.setItem('qm_fails', String(fails));
    sessionStorage.setItem('qm_last', String(Date.now()));
  } catch (e) { fails = 0; }
  const delay = Math.min(60000, fails < 3 ? RETRY_MS : RETRY_MS * 2 ** (fails - 2));
  if (fails >= 3) say('failed ' + fails + ' times in a row; next try in ' + Math.round(delay / 1000) + ' s', 'bad');
  setTimeout(function check() {
    fetch('/status', { cache: 'no-store' })
      .then((r) => { if (r.ok) location.reload(); else throw new Error(); })
      .catch(() => setTimeout(check, RETRY_MS));
  }, delay);
}
// Some browsers only grant the screen wake lock after a tap; any tap re-asks.
document.addEventListener('click', () => {
  if ('wakeLock' in navigator) navigator.wakeLock.request('screen').catch(() => {});
});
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
        self.lock = threading.Event()
        self.done = threading.Event()
        self.max_workers = 1
        self.vacant: list = []          # browser stages whose device dropped
        self.have: dict[str, set] = {}  # device name -> {"model:start-end"} it holds
        self.dev: dict[str, str] = {}   # seat name -> stable device id from the page
        self.seat_lock = threading.Lock()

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


def make_handler(state: HostState):
    from .webbk import ENGINE_JS, SHADER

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
            if route == "/":
                from .webui import PAGE

                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                return
            if route == "/status":
                stages = ([{"name": st.name, "layers": list(st.layers)}
                           for st in state.pipeline.stages] if state.pipeline else [])
                body = json.dumps({"model": state.model_id,
                                   "peers": stages}).encode()
                self._send(200, body, "application/json")
                return
            if route == "/diag/report":
                from urllib.parse import parse_qs, urlparse

                query = parse_qs(urlparse(self.path).query)
                message = (query.get("msg") or [""])[0][:400]
                print(json.dumps({"event": "page_diag", "worker": query.get("name", [""])[0],
                                  "msg": message}), flush=True)
                self._send(200, b'{"ok":true}', "application/json")
                return
            if route == "/worker":
                self._send(200, WORKER_PAGE.encode(), "text/html; charset=utf-8")
                return
            if route == "/shader.js":
                body = "window.SHADER_SRC = " + json.dumps(SHADER) + ";\n" + ENGINE_JS
                self._send(200, body.encode(), "text/javascript; charset=utf-8")
                return
            if route == "/shard":
                from urllib.parse import parse_qs, urlparse

                query = parse_qs(urlparse(self.path).query)
                start = int(query.get("start", ["0"])[0])
                end = int(query.get("end", ["1"])[0])
                from .shard import get_shard

                manifest, blob = get_shard(state.model_path, start, end)
                if query.get("meta"):
                    self._send(200, json.dumps(manifest).encode(), "application/json")
                else:
                    view = memoryview(blob)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    for offset in range(0, len(view), 1 << 20):
                        self.wfile.write(view[offset:offset + (1 << 20)])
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
            if self.path.split("?")[0] != "/chat":
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            coordinator = state.coordinator
            if coordinator is None:
                self._send(503, b'{"error":"no workers connected yet"}',
                           "application/json")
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
                with state.chat_lock:
                    state.pipeline.check_alive(timeout=5.0)
                    # Every stage starts each prompt from position 0: the browser
                    # keeps one KV cache and ignores session ids.
                    state.pipeline.reset_all()
                    result = coordinator.generate(prompt, max_tokens=max_tokens,
                                                  temperature=0.0, on_token=emit)
                    print(json.dumps({"event": "chat_done", **produced,
                                      "prompt_tokens": result.prompt_tokens,
                                      "generated": len(result.tokens) - result.prompt_tokens,
                                      "text": result.text[:80],
                                      "timing": _token_timing(result),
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


def serve_host(model_path: str, layers: tuple[int, int], token: str, host: str,
               port: int, tls: bool, check: bool, workers: int = 1,
               phone_layers: int = 0, generate: bool = False,
               prompt: str = "In two sentences, what is a peer-to-peer inference pod?",
               max_tokens: int = 48, rows: int = 1, chat: bool = False,
               plan: str = "even", mac_max_layers: int = 0,
               desktop_budget_mb: int = 0, budgets: dict | None = None) -> int:
    from .qwen3 import load_config

    cfg, _ = load_config(model_path)
    state = HostState(model_path, cfg.hidden, token)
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
                      "workers": workers, "worker_page": worker_url, "tls": tls}),
          flush=True)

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

    per_layer = (cfg.hidden * (cfg.heads * cfg.head_dim) * 2
                 + cfg.hidden * (cfg.kv_heads * cfg.head_dim) * 2
                 + cfg.hidden * cfg.intermediate * 3)
    if device == "mps" and per_layer * layers * 4 > 6 * 1024 ** 3:
        return torch.float16
    return torch.float32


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
    return (cfg.hidden * (cfg.heads * cfg.head_dim) * 2
            + cfg.hidden * (cfg.kv_heads * cfg.head_dim) * 2
            + cfg.hidden * cfg.intermediate * 3)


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


def mac_ms_per_layer(model_path: str, cfg, device: str, dtype) -> float:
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
    """Layers the Mac can hold next to the fp32 embed + head, leaving headroom."""
    import subprocess

    import torch

    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                               text=True).stdout.strip() or 16 * 1024 ** 3)
    edges = cfg.vocab * cfg.hidden * 4 * 2
    per_layer = _layer_params(cfg) * (2 if dtype == torch.float16 else 4)
    room = total * 0.72 - edges - 1024 ** 3
    return max(1, int(room // per_layer))


def auto_plan(model_path, cfg, order, measured, mac_max_layers=0):
    """Speed-aware placement (see mesh.planner). Returns (names, ranges, local_start)."""
    import torch

    from .planner import Device, plan_latency, ranges_from_plan

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = mac_dtype(cfg, cfg.layers, device)
    mac_ms = mac_ms_per_layer(model_path, cfg, device, dtype)
    mac_cap = mac_max_layers or mac_layer_budget(cfg, dtype)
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
        self._lock = threading.Lock()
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
            if reply.get("op") in ("tick", "progress"):
                continue               # radio keep-awake / load progress, not replies
            print(json.dumps({"event": "reader_frame", "worker": self.name,
                              "id": reply.get("id"), "op": reply.get("op"),
                              "bytes": len(payload)}), flush=True)
            self._pending[reply.get("id")] = (reply, payload)
            event = self._events.get(reply.get("id"))
            if event is not None:
                event.set()

    def _call(self, header: dict, blob: bytes = b"", timeout: float = 180.0):
        from .protocol import send_frame

        if self._closed:
            raise ConnectionError(f"{self.name} is reconnecting")
        self._ensure_reader()
        with self._lock:
            self._id += 1
            request_id = self._id
            event = threading.Event()
            self._events[request_id] = event
            send_frame(self.conn.sock, dict(header, id=request_id), blob)
            if not event.wait(timeout):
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

    def forward(self, session: str, start: int, x):
        import numpy as np

        rows, hidden = x.shape
        frame = {"op": "forward", "session": session, "start_pos": int(start),
                 "n": int(rows), "hidden": int(hidden)}
        import time as _t

        t0 = _t.perf_counter()
        payload = x.detach().cpu().numpy().astype("<f4").tobytes()
        t1 = _t.perf_counter()
        reply, blob = self._call(frame, payload)
        t2 = _t.perf_counter()
        self.last_ms = float(reply.get("ms", 0.0))
        # host-side view of this hop: prep (tensor -> bytes) and call wall time;
        # wall - device ms = network + framing + page handling
        self.last_prep_ms = (t1 - t0) * 1000.0
        self.last_wall_ms = (t2 - t1) * 1000.0
        out = np.frombuffer(blob, dtype="<f4")
        if out.size != rows * hidden:
            raise RuntimeError(f"{self.name}: expected {rows*hidden} values, got {out.size}")
        return __import__("torch").from_numpy(out.reshape(rows, hidden).copy())

    def reset(self, session: str) -> None:
        self._call({"op": "reset", "session": session})

    def truncate(self, session: str, keep: int) -> None:
        self._call({"op": "truncate", "session": session, "keep": int(keep)})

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

        begin = time.perf_counter()
        out = self.runner.forward(session, start, x)
        if out.device.type == "mps":      # GPU work is async: time it for real
            __import__("torch").mps.synchronize()
        self.last_ms = (time.perf_counter() - begin) * 1000.0
        # The Mac's layers may run in fp16; everything after them is fp32.
        return out.float() if out.dtype != __import__("torch").float32 else out

    def reset(self, session: str) -> None:
        self.runner.reset(session)

    def truncate(self, session: str, keep: int) -> None:
        self.runner.truncate(session, keep)

    def stats(self) -> dict:
        return dict(self.runner.stats(), name=self.name, transport="in-process",
                    last_ms=self.last_ms)


class HostPipeline:
    """Ordered stages; the same duck type `Coordinator` expects from Pipeline."""

    verify_every = 0

    def __init__(self, stages, cfg=None):
        self.stages = stages
        self.cfg = cfg

    def forward(self, session: str, start: int, x):
        for stage in self.stages:
            x = stage.forward(session, start, x)
        return x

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
