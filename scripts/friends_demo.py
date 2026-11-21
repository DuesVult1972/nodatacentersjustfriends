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
        for i, w in enumerate(WORDS[:max_tokens]):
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


class FakePeer:
    def __init__(self, name, dev, work):
        self.name, self.dev, self.forwards_ok = name, dev, work


class FakeFleet:
    status = "DEMO: 3 devices serving"
    peers = {i: FakePeer(n, d, w) for i, (n, d, w) in enumerate([
        ("iPhone 11 Pro", "demo-dev-1", 412), ("iPad 8", "demo-dev-2", 388),
        ("Windows laptop", "demo-dev-3", 951), ("iPhone XR", "demo-dev-4", 0)])}

    def summary(self):
        return {"status": self.status, "mac_layers": 24, "devices": [
            {"name": "iPhone 11 Pro", "kind": "ios-webgpu", "layers": [0, 3], "state": "serving",
             "ms_per_layer": 21.8},
            {"name": "iPad 8", "kind": "ios-webgpu", "layers": [3, 6], "state": "serving",
             "ms_per_layer": 24.0},
            {"name": "Windows laptop", "kind": "webgpu", "layers": [6, 14], "state": "serving",
             "ms_per_layer": 20.9},
            {"name": "iPhone XR", "kind": "ios-webgl", "layers": None, "state": "standby"}]}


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
    state.demo_regions = [   # DEMO camps (made up)
        {"name": "Upstate camp", "spot": "na-east", "online": 6, "available": 4, "active": 3, "you": True},
        {"name": "Rockies camp", "spot": "na-west", "online": 9, "available": 7, "active": 0, "you": False},
        {"name": "Lisbon camp", "spot": "europe", "online": 4, "available": 3, "active": 3, "you": False},
        {"name": "Osaka camp", "spot": "asia", "online": 2, "available": 2, "active": 0, "you": False}]
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--bind", default="127.0.0.1",
                    help="0.0.0.0 lets a page opened by LAN address act as a non-host device")
    ap.add_argument("--empty", action="store_true", help="nothing connected, no models, no DEMO data")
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
                for kind, attr in (("crew", "coordinator"), ("scout", "light")):
                    v = (q.get(kind) or [""])[0]
                    if v:
                        FAIL[kind] = v == "fail"
                        setattr(state, attr, None if v == "down" else saved[attr])
                self._send(200, json.dumps({"fail": FAIL, "crew": state.coordinator is not None,
                                            "scout": state.light is not None}).encode(), "application/json")
                return
            if self.path.startswith("/demo/seed"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                js = "".join(f"localStorage.setItem({json.dumps(k)}, {json.dumps(q[k][0])});"
                             for k in ("ndc_conv2", "ndc_theme", "ndc_calm", "ndc_joined") if k in q)
                to = q.get("to", ["/"])[0]
                w = q.get("frame", [""])[0]      # phone width: Chrome windows can't go below 500 px
                go = (f"document.body.innerHTML='<iframe src=\"'+{json.dumps(to)}+'\" style=\"border:0;width:{int(w)}px;height:100vh\"></iframe>';"
                      if w else f"location.replace({json.dumps(to)});")
                page = f"<body style=margin:0><script>{js}{go}</script></body>"
                self._send(200, page.encode(), "text/html")
                return
            super().do_GET()

    server = ThreadingHTTPServer((args.bind, args.port), Demo)
    print(f"DEMO friends pages: http://127.0.0.1:{args.port}/  and  /worker", flush=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
