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
</style></head>
<body><main>
<h1>Contribute this device</h1>
<p class="muted">Keeps this tab in the foreground. The coordinator sends layer work
here; nothing else is uploaded.</p>
<button id="btn" onclick="go()">Start contributing</button>
<pre id="log">idle</pre>
<script type="module">
import { workerMain } from '/shader.js';
const el = document.getElementById('log');
const lines = [];
const say = (s, cls) => {
  lines.push(cls ? `<span class="${cls}">${s}</span>` : s);
  el.innerHTML = lines.slice(-14).join('\\n');
};
function go() {
  document.getElementById('btn').disabled = true;
  const p = new URLSearchParams(location.search);
  const token = p.get('token') || '';
  const name = p.get('name') || 'browser';
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const wsUrl = `${scheme}://${location.host}/ws?token=${encodeURIComponent(token)}&name=${name}`;
  say('connecting to ' + wsUrl, 'muted');
  workerMain({ shardUrl: '/shard', wsUrl, onStatus: (s, cls) => say(s, cls) })
    .then(() => { document.getElementById('btn').disabled = false; });
}
window.go = go;
</script>
</main></body></html>
"""


class HostState:
    def __init__(self, model_path: str, hidden: int, token: str):
        self.model_path = model_path
        self.hidden = hidden
        self.token = token
        self.worker: dict | None = None
        self.conn = None
        self.lock = threading.Event()
        self.done = threading.Event()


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
            sock = WSSocket(self.connection, "/ws", dict(self.headers.items()))
            if state.conn is not None:
                # One worker per host until Stage-over-WebSocket lands: a second
                # device would silently take over the first one's connection.
                from .protocol import send_frame as _send

                try:
                    _send(sock, {"op": "hello", "ok": False,
                                 "error": "this host already has a worker. Stop the "
                                          "other tab, or start a second host on "
                                          "another port."})
                finally:
                    sock.close()
                print(json.dumps({"event": "worker_rejected", "reason": "busy"}),
                      flush=True)
                return
            from .protocol import Connection, recv_frame, send_frame

            conn = Connection(sock, f"ws:{name}")
            state.conn, state.worker = conn, {"name": name}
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

        def log_message(self, *args) -> None:
            return

    return Handler


def serve_host(model_path: str, layers: tuple[int, int], token: str, host: str,
               port: int, tls: bool, check: bool) -> int:
    from .qwen3 import load_config

    cfg, _ = load_config(model_path)
    state = HostState(model_path, cfg.hidden, token)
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
    print(json.dumps({"event": "host_ready", "urls": links, "layers": list(layers),
                      "worker_page": worker_url, "tls": tls}), flush=True)
    # Record the details so `mesh link --worker` can build an AirDrop-able file.
    Path("host.json").write_text(json.dumps(
        {"url": worker_url, "token": token, "port": port, "layers": list(layers),
         "tls": tls, "urls": links}, indent=2) + "\n")

    if not check:
        try:
            while True:
                threading.Event().wait(1.0)
        except KeyboardInterrupt:
            return 0

    # --check: wait for a browser worker, then probe it over the wire
    print(json.dumps({"event": "waiting_for_worker",
                      "open": f"{links[0]}/worker?token={token}&name=probe"}), flush=True)
    if not state.lock.wait(timeout=180):
        print(json.dumps({"event": "check_failed", "error": "no worker connected"}),
              flush=True)
        return 1
    try:
        from .gpucheck import case_vector, compare
        from .protocol import recv_frame, send_frame

        start, end = layers
        hello = {"op": "hello", "proto": 1, "token": token, "model": Path(model_path).name,
                 "start": start, "end": end, "session": "probe"}
        send_frame(state.conn.sock, hello)
        reply, _ = recv_frame(state.conn.sock)
        print(json.dumps({"event": "worker_hello", "reply": reply}), flush=True)

        vector = case_vector(cfg.hidden)
        frame = {"op": "forward", "session": "probe", "start_pos": 0, "n": 1,
                 "hidden": cfg.hidden, "token": token}
        send_frame(state.conn.sock, frame, vector.tobytes())
        reply, blob = recv_frame(state.conn.sock)
        got = __import__("numpy").frombuffer(blob, dtype="<f4")
        report = compare(model_path, start, end, got)
        report["transport"] = "websocket"
        report["worker"] = reply
        Path("evidence").mkdir(exist_ok=True)
        Path("evidence/wire-parity.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"event": "wire_parity", "report": report}), flush=True)
        ok = report["quantized"]["relative_l2"] < 1e-3
        print(json.dumps({"event": "check_done", "ok": ok,
                          "note": "keeping the worker connected; reload the page to "
                                  "re-run, Ctrl-C to stop"}), flush=True)
        # Keep serving so the AirDropped link stays useful; the device stays
        # connected and idle instead of being dropped after one probe.
        try:
            while True:
                threading.Event().wait(1.0)
        except KeyboardInterrupt:
            return 0
        return 0 if ok else 1
    except Exception as exc:  # noqa: BLE001 - report the failure
        print(json.dumps({"event": "check_failed", "error": str(exc)}), flush=True)
        state.done.set()
        return 1
