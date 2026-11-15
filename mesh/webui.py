"""Local web UI: a browser chat window onto a mesh cluster.

    python -m mesh.cli web --nodes nodes.json --port 8765

Binds to 127.0.0.1 by default (no authentication on the UI, so keep it local).
Tokens stream to the browser as they are produced.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .probe import PAGE as PROBE_PAGE
from .webbk import ENGINE_JS, SHADER, SELFTEST_PAGE

REPORTS: list[dict] = []

PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen Mesh</title>
<style>
 :root { color-scheme: dark; }
 body { font: 16px/1.5 -apple-system, system-ui, sans-serif; margin: 0;
        background: #0e1116; color: #e6e9ef; }
 header { padding: 14px 20px; border-bottom: 1px solid #232833; display: flex;
          gap: 16px; align-items: baseline; }
 h1 { font-size: 17px; margin: 0; font-weight: 600; }
 #plan { color: #8b94a7; font-size: 13px; }
 main { max-width: 760px; margin: 0 auto; padding: 20px; }
 textarea { width: 100%; min-height: 84px; padding: 12px; border-radius: 10px;
            border: 1px solid #2c323f; background: #151a22; color: inherit;
            font: inherit; resize: vertical; }
 button { margin-top: 10px; padding: 10px 18px; border-radius: 9px; border: 0;
          background: #4f7cff; color: white; font: inherit; font-weight: 600;
          cursor: pointer; }
 button:disabled { background: #2c3550; cursor: default; }
 #out { white-space: pre-wrap; margin-top: 18px; min-height: 80px; }
 #meta { color: #8b94a7; font-size: 13px; margin-top: 8px; }
</style></head>
<body>
<header><h1>Qwen Mesh</h1><span id="plan">loading cluster…</span></header>
<main>
  <textarea id="q" placeholder="Ask the model something…"></textarea>
  <button id="go" onclick="ask()">Send</button>
  <div id="out"></div>
  <div id="meta"></div>
</main>
<script>
const out = document.getElementById('out');
const meta = document.getElementById('meta');
const go = document.getElementById('go');
fetch('/status').then(r => r.json()).then(s => {
  document.getElementById('plan').textContent =
    s.model + ' · ' + s.peers.map(p => p.name + ' ' + p.layers[0] + '-' + p.layers[1]).join(' · ');
}).catch(() => document.getElementById('plan').textContent = 'cluster offline');
async function ask() {
  const prompt = document.getElementById('q').value.trim();
  if (!prompt) return;
  out.textContent = ''; meta.textContent = '…'; go.disabled = true;
  const t0 = performance.now();
  try {
    const r = await fetch('/chat', {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify({prompt})});
    if (!r.ok) throw new Error(await r.text());
    const reader = r.body.getReader(); const dec = new TextDecoder();
    let tokens = 0;
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      out.textContent += dec.decode(value);
      tokens++;
      meta.textContent = tokens + ' chunks · ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s';
    }
    const secs = (performance.now() - t0) / 1000;
    meta.textContent = meta.textContent + ' · ' + (tokens / secs).toFixed(1) + ' tok/s';
  } catch (e) {
    out.textContent = 'Error: ' + e.message;
  } finally { go.disabled = false; }
}
</script>
</body></html>
"""


class Handler(BaseHTTPRequestHandler):
    coordinator = None
    plan: list[dict] = []
    model_id = "model"
    model_path = "models/Qwen3-0.6B"
    hidden = 1024
    lock = threading.Lock()

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        # A single 400 MB write to a socket fails with ENOBUFS; stream it.
        view = memoryview(body)
        chunk = 1 << 20
        for offset in range(0, len(view), chunk):
            self.wfile.write(view[offset:offset + chunk])

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        try:
            self._route_get()
        except Exception as exc:  # noqa: BLE001 - never drop the connection silently
            import traceback

            traceback.print_exc()
            self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")

    def _route_get(self) -> None:
        if self.path.split("?")[0] == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            return
        route = self.path.split("?")[0]
        if route == "/gpu/selftest":
            self._send(200, SELFTEST_PAGE.encode(), "text/html; charset=utf-8")
            return
        if route == "/shader.js":
            body = ("window.SHADER_SRC = " + json.dumps(SHADER) + ";\n" + ENGINE_JS)
            self._send(200, body.encode(), "text/javascript; charset=utf-8")
            return
        if route == "/shard":
            from urllib.parse import parse_qs, urlparse

            query = parse_qs(urlparse(self.path).query)
            start = int(query.get("start", ["0"])[0])
            end = int(query.get("end", ["1"])[0])
            from .shard import get_shard

            manifest, blob = get_shard(self.model_path, start, end)
            if query.get("meta"):
                self._send(200, json.dumps(manifest).encode(), "application/json")
            else:
                self._send(200, blob, "application/octet-stream")
            return
        if route == "/gpu/case":
            from .gpucheck import case_vector

            body = json.dumps({"input": case_vector(self.hidden).tolist(),
                               "position": 0}).encode()
            self._send(200, body, "application/json")
            return
        if self.path.split("?")[0] == "/probe":
            self._send(200, PROBE_PAGE.encode(), "text/html; charset=utf-8")
            return
        if self.path.split("?")[0] == "/status":
            body = json.dumps({
                "model": self.model_id,
                "peers": self.plan,
                "roles": {"coordinator": True, "worker": True, "client": True},
                "note": "browser clients can chat; a browser is not a worker until "
                        "the WGSL block kernels exist (docs/WEBGPU.md)",
            }).encode()
            self._send(200, body, "application/json")
            return
        self._send(404, b'{"error":"not found"}', "application/json")

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        if self.path.split("?")[0] == "/gpu/report":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                from pathlib import Path

                from .gpucheck import run_report

                report = run_report(self.model_path, payload,
                                    Path("evidence/gpu-parity.json"))
                print(json.dumps({"event": "gpu_parity", "report": report}), flush=True)
                self._send(200, json.dumps(report).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001 - report the failure to the page
                print(json.dumps({"event": "gpu_parity_error", "error": str(exc)}), flush=True)
                self._send(400, json.dumps({"error": str(exc)}).encode(),
                           "application/json")
            return
        if self.path.split("?")[0] == "/probe/report":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 64_000:
                    raise ValueError("bad report size")
                report = json.loads(self.rfile.read(length))
                REPORTS.append(report)
                print(json.dumps({"event": "probe_report", "report": report}), flush=True)
                from pathlib import Path

                Path("evidence").mkdir(exist_ok=True)
                Path("evidence/webgpu-probe.json").write_text(
                    json.dumps(REPORTS, indent=2) + "\n")
                self._send(200, b'{"ok":true}', "application/json")
            except (ValueError, json.JSONDecodeError) as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            return
        if self.path.split("?")[0] != "/chat":
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64_000:
                raise ValueError("bad request size")
            payload = json.loads(self.rfile.read(length))
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt required")
            max_tokens = int(payload.get("max_tokens", 128))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(_token: int, text: str) -> None:
            try:
                self.wfile.write(text.encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise KeyboardInterrupt

        try:
            with self.lock:   # one request at a time: the pipeline is single-flight
                self.coordinator.generate(prompt, max_tokens=max_tokens,
                                          temperature=0.0, on_token=emit)
        except KeyboardInterrupt:
            return
        except Exception as exc:  # noqa: BLE001 - surface the error to the page
            try:
                self.wfile.write(f"\n[error: {exc}]".encode())
            except OSError:
                pass

    def log_message(self, *args) -> None:  # quiet
        return


def serve(coordinator, model_id: str, plan: list[dict], host: str = "127.0.0.1",
          port: int = 8765, model_path: str = "models/Qwen3-0.6B",
          hidden: int = 1024) -> None:
    Handler.coordinator = coordinator
    Handler.model_id = model_id
    Handler.model_path = model_path
    Handler.hidden = hidden
    Handler.plan = plan
    server = ThreadingHTTPServer((host, port), Handler)
    info = {"event": "web_ready", "url": f"http://{host}:{port}", "model": model_id}
    if host in ("0.0.0.0", "::", ""):
        from .link import lan_addresses

        info["lan_urls"] = [f"http://{address}:{port}" for address in lan_addresses()]
    print(json.dumps(info), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
