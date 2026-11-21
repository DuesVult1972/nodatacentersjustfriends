"""No Data Centers, Just Friends -- UI V2, "Fox Scout" (2026-11-20).

One assistant, one chat. Scout (a small local model on the host) answers what it
can; when a request looks like deep work it CALLS IN THE CREW (the pooled model)
on its own -- no mode switch. The routing rule is tunable (env, below), every
crew card says why it was called, and typing "ask the crew" / "just you, Scout"
corrects it in plain words.

Using the crew (the shared network) requires contributing: the asking device must
be in the pool and have answered real work (forwards). The host Mac always counts.
QWENMESH_OPEN_CREW=1 turns the check off for development.

    /                 chat (Scout + crew cards), map, gear tabs
    /worker           Join the crew: onboarding keyed off the engine's real lines
    /friends/status   live counts, regions (privacy-thresholded), gear, eligibility
    /jobs ...         job board (mesh/jobs.py)
    /static/fox/*     the Fox Scout poses (cut from Butch's character sheet)

Nothing on these pages is invented. DEMO data (scripts/friends_demo.py) says DEMO.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from .jobs import JobBoard

HISTORY = 12                       # messages of context sent with each request
MIN_CLUSTER = 3                    # map: counts below this show as "fewer than 3"
FOX_DIR = Path(__file__).parent / "static" / "fox"
FOX = {p.stem for p in FOX_DIR.glob("*.webp")}

# ---------------------------------------------------------------------------
# routing: Scout or the crew (tunable, observable, correctable)
# ---------------------------------------------------------------------------
ROUTE_WORDS = int(os.environ.get("QWENMESH_ROUTE_WORDS", "60"))
DEEP = [w.strip() for w in os.environ.get(
    "QWENMESH_ROUTE_KEYWORDS",
    "plan,strategy,analyze,analyse,compare,research,step by step,in depth,detailed,"
    "essay,report,write code,debug,proof,itinerary,business plan,outline").split(",") if w.strip()]
ASK_CREW = re.compile(r"\b(ask|call|get|bring)( in)? the crew\b|\bthink (really )?hard\b", re.I)
ASK_SCOUT = re.compile(r"\bjust (you|scout)\b|\bquick answer\b|\bno crew\b", re.I)


def route(text: str) -> tuple[str, str]:
    """('scout'|'crew', reason) for the user's latest message."""
    if ASK_SCOUT.search(text):
        return "scout", "you asked Scout to answer"
    if ASK_CREW.search(text):
        return "crew", "you asked for the crew"
    words = len(text.split())
    if words >= ROUTE_WORDS:
        return "crew", f"a long request ({words} words)"
    low = text.lower()
    for k in DEEP:
        if re.search(r"\b" + re.escape(k.lower()) + r"\b", low):
            return "crew", f"it asks for deeper work (“{k}”)"
    return "scout", "a quick one Scout can handle"


# ---------------------------------------------------------------------------
# Scout's model: a small model on the host Mac
# ---------------------------------------------------------------------------
class LightModel:
    def __init__(self, path: str):
        self.path = path
        self.name = Path(path).name
        self.state = "loading"
        self.error = ""
        self.coord = None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            import torch

            from .coordinator import Coordinator
            from .gpucheck import dequantized_blocks
            from .host import HostPipeline, LocalStage
            from .qwen3 import GPU_LOCK, BlockRunner, load_config

            cfg, _ = load_config(self.path)
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.float16 if device == "mps" else torch.float32
            with GPU_LOCK:   # packed 4-bit on the Mac: ~1 GB for 1.7B, beside the pool's layers
                blocks = dequantized_blocks(self.path, 0, cfg.layers, dtype=dtype, device=device,
                                            q4mac=(device == "mps"))
                runner = BlockRunner(cfg, blocks, 0, device=device, dtype=dtype, max_sessions=6)
            stage = LocalStage(runner, (0, cfg.layers), name="light")
            self.coord = Coordinator(self.path, HostPipeline([stage], cfg), device=device,
                                     dtype=torch.float32)
            self.state = "ready"
            print(json.dumps({"event": "light_ready", "model": self.name}), flush=True)
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.state, self.error = "error", str(exc)[:200]
            print(json.dumps({"event": "light_error", "error": self.error}), flush=True)

    def run(self, messages, max_tokens, emit) -> None:
        ids = messages_ids(self.coord.tokenizer, messages)
        self.coord.generate_ids(ids, max_tokens=max_tokens, temperature=0.0,
                                on_token=lambda _t, text: emit(text))


def messages_ids(tokenizer, messages: list) -> list[int]:
    msgs = [{"role": m["role"], "content": str(m["content"])[:8000]}
            for m in messages[-HISTORY:] if m.get("role") in ("user", "assistant")]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    return tokenizer.encode(text, add_special_tokens=False)


# ---------------------------------------------------------------------------
# wiring into the host
# ---------------------------------------------------------------------------
def heavy_name(state) -> str:
    return Path(state.model_path).name


def attach(state, light_path: str | None = None) -> None:
    """Give a HostState its job board (and Scout's model, if configured)."""
    if getattr(state, "jobs", None) is not None:
        return
    light_path = light_path or os.environ.get("QWENMESH_LIGHT", "")
    state.light = LightModel(light_path) if light_path else None

    def heavy_ok():
        if state.coordinator is None:
            why = state.fleet.status if state.fleet is not None else "no devices connected yet"
            return False, "the crew isn't ready: " + why, heavy_name(state)
        return True, "", heavy_name(state)

    def light_ok():
        lm = state.light
        if lm is None:
            return False, "Scout's own model is off on this host (start it with --light)", ""
        if lm.state != "ready":
            return False, f"Scout's model is {lm.state}" + (f": {lm.error}" if lm.error else ""), lm.name
        return True, "", lm.name

    def heavy_run(messages, max_tokens, emit):
        state.pipeline.check_alive(timeout=5.0)
        ids = messages_ids(state.coordinator.tokenizer, messages)
        state.coordinator.generate_ids(ids, max_tokens=max_tokens, temperature=0.0,
                                       on_token=lambda _t, text: emit(text))

    state.jobs = JobBoard(
        runners={"light": lambda m, n, e: state.light.run(m, n, e), "heavy": heavy_run},
        slots={"light": threading.BoundedSemaphore(2), "heavy": state.chat_slots},
        available={"light": light_ok, "heavy": heavy_ok})


def _peers(state) -> list[dict]:
    """Devices with their (private) device id and verified work, for internal use."""
    out = []
    if state.fleet is not None:
        summary = state.fleet.summary().get("devices", [])
        peers = {getattr(p, "name", ""): p for p in getattr(state.fleet, "peers", {}).values()}
        for d in summary:
            p = peers.get(d.get("name"))
            out.append(dict(d, dev=getattr(p, "dev", "") if p else "",
                            work=getattr(p, "forwards_ok", 0) if p else 0))
    elif state.pipeline is not None:
        for st in state.pipeline.stages:
            if st.name in ("mac", "light"):
                continue
            out.append({"name": st.name, "layers": list(st.layers), "state": "serving",
                        "dev": state.dev.get(st.name, ""), "work": getattr(st, "forwards_ok", 0)})
    return out


def eligibility(state, dev: str, client: str) -> tuple[bool, str]:
    """Can this caller use the crew? Contribution = in the pool AND answered real work."""
    if os.environ.get("QWENMESH_OPEN_CREW") == "1":
        return True, "open crew (development setting)"
    if client in ("127.0.0.1", "::1", "localhost") and os.environ.get("QWENMESH_LOCAL_IS_HOST", "1") == "1":
        return True, "this is the host camp"
    if not dev:
        return False, "join the crew to use the shared network"
    for p in _peers(state):
        if p["dev"] and p["dev"] == dev:
            if p["work"] > 0:
                return True, f"contributing ({p['work']} pieces of verified work)"
            return False, "you've joined; waiting for your first verified work"
    return False, "join the crew to use the shared network"


def _mask(n: int) -> int | str:
    return n if n >= MIN_CLUSTER else f"fewer than {MIN_CLUSTER}"


def friends_status(state, dev: str = "", client: str = "") -> dict:
    """online = connected; contributing = holding layers; active = in a crew answer now."""
    peers = _peers(state)
    jobs = state.jobs.counts()
    busy = jobs["heavy"]["processing"] > 0
    online = [d for d in peers if d.get("state") in ("serving", "standby")]
    contributing = [d for d in peers if d.get("state") == "serving"]
    active = len(contributing) if busy else 0
    ok_h, why_h, name_h = state.jobs.available["heavy"]()
    ok_l, why_l, name_l = state.jobs.available["light"]()
    lm = getattr(state, "light", None)
    eligible, why_e = eligibility(state, dev, client)
    demo = bool(getattr(state, "demo", False))
    region = getattr(state, "demo_regions", None)
    if region is None:      # the real pool is one place: this host's camp (coarse label only)
        region = [{"name": os.environ.get("QWENMESH_REGION", "Home camp"),
                   "spot": os.environ.get("QWENMESH_REGION_SPOT", ""),
                   "online": len(online), "available": len(contributing), "active": active,
                   "you": True}]
    regions = [dict(r, online=_mask(r["online"]), available=_mask(r["available"]),
                    active=_mask(r["active"])) for r in region]
    gear = [{"name": d.get("name"), "kind": d.get("kind"), "layers": d.get("layers"),
             "state": d.get("state"), "ms_per_layer": d.get("ms_per_layer"),
             "work": d.get("work", 0), "this": bool(dev and d.get("dev") == dev)} for d in peers]
    return {
        "demo": demo, "at": time.time(),
        "status": state.fleet.status if state.fleet is not None else "",
        "counts": {"online": len(online), "contributing": len(contributing), "active": active},
        "regions": regions, "gear": gear,
        "host_layers": (state.fleet.summary().get("mac_layers") if state.fleet is not None
                        else None),
        "crew": {"available": ok_h, "why": why_h, "model": name_h, "preview": True},
        "scout": {"available": ok_l, "why": why_l, "model": name_l,
                  "state": lm.state if lm else "off"},
        "me": {"eligible": eligible, "why": why_e},
        "jobs": jobs,
        "since": {"opened": state.jobs.opened, "crew_jobs": state.jobs.done["heavy"]["jobs"],
                  "crew_words": state.jobs.done["heavy"]["tokens"],
                  "scout_jobs": state.jobs.done["light"]["jobs"]},
        "route": {"min_words": ROUTE_WORDS, "keywords": DEEP},
    }


def _json(handler, status: int, obj) -> None:
    handler._send(status, json.dumps(obj).encode(), "application/json")


def _client(handler) -> str:
    try:
        return handler.client_address[0]
    except Exception:  # noqa: BLE001
        return ""


def handle_get(handler, state, route_path: str) -> bool:
    from urllib.parse import parse_qs, urlparse

    if route_path == "/":
        handler._send(200, HOME_PAGE.encode(), "text/html; charset=utf-8")
        return True
    if route_path == "/worker":
        handler._send(200, WORKER_PAGE.encode(), "text/html; charset=utf-8")
        return True
    if route_path == "/friends/status":
        q = parse_qs(urlparse(handler.path).query)
        _json(handler, 200, friends_status(state, (q.get("dev") or [""])[0][:40], _client(handler)))
        return True
    if route_path.startswith("/static/fox/"):
        name = route_path.rsplit("/", 1)[-1].removesuffix(".webp")
        if name not in FOX:
            _json(handler, 404, {"error": "no such pose"})
            return True
        body = (FOX_DIR / f"{name}.webp").read_bytes()
        handler.send_response(200)
        handler.send_header("Content-Type", "image/webp")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "public, max-age=86400")
        handler.end_headers()
        handler.wfile.write(body)
        return True
    if route_path.startswith("/jobs/"):
        job = state.jobs.get(route_path.split("/")[2])
        _json(handler, 200 if job else 404, job or {"error": "no such job"})
        return True
    return False


def submit_auto(state, messages: list, dev: str, client: str, **kw):
    """Scout decides: answer locally or call in the crew (with the reason)."""
    text = str(messages[-1].get("content", "")) if messages else ""
    want, why = route(text)
    ok_l, why_l, _ = state.jobs.available["light"]()
    ok_h, why_h, _ = state.jobs.available["heavy"]()
    eligible, why_e = eligibility(state, dev, client)
    if want == "crew":
        if ok_h and eligible:
            return state.jobs.submit("heavy", messages, note=f"Scout called the crew: {why}", **kw)
        if ok_l:
            blocked = why_h if not ok_h else why_e
            return state.jobs.submit("light", messages,
                                     note=f"Scout answered alone ({blocked})", **kw)
        raise RuntimeError(why_h if not ok_h else why_e)
    if ok_l:
        return state.jobs.submit("light", messages, note=f"Scout answered: {why}", **kw)
    if ok_h and eligible:
        return state.jobs.submit("heavy", messages,
                                 note="Scout's model is off, so the crew took it", **kw)
    raise RuntimeError(why_l if eligible else why_e)


def handle_post(handler, state, route_path: str) -> bool:
    if route_path == "/jobs":
        try:
            length = int(handler.headers.get("Content-Length", "0"))
            if not 0 < length <= 200_000:
                raise ValueError("bad request size")
            body = json.loads(handler.rfile.read(length))
            messages = body.get("messages") or []
            if not isinstance(messages, list):
                raise ValueError("messages must be a list")
            kw = {"max_tokens": min(int(body.get("max_tokens", 400)), 1024),
                  "conversation_id": str(body.get("conversation_id", ""))[:40],
                  "context_version": int(body.get("context_version", 0))}
            mode = body.get("mode", "auto")
            dev = str(handler.headers.get("X-NDC-Device", ""))[:40]
            if mode == "auto":
                job = submit_auto(state, messages, dev, _client(handler), **kw)
            elif mode == "heavy" and not eligibility(state, dev, _client(handler))[0]:
                raise RuntimeError(eligibility(state, dev, _client(handler))[1])
            else:                            # explicit mode: development/tests only
                job = state.jobs.submit(mode, messages, **kw)
        except RuntimeError as exc:
            _json(handler, 503, {"error": str(exc)})
            return True
        except (ValueError, json.JSONDecodeError) as exc:
            _json(handler, 400, {"error": str(exc)})
            return True
        _json(handler, 200, state.jobs.get(job.id))
        return True
    if route_path.startswith("/jobs/") and route_path.endswith("/cancel"):
        _json(handler, 200, {"cancelled": state.jobs.cancel(route_path.split("/")[2])})
        return True
    return False


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
CSS = r"""
:root, [data-theme="frontier"] {
  --cream: #fff1d4; --paper: #fff8e8; --orange: #f47a27; --green: #2d7b4c; --mustard: #f6c84a;
  --sky: #63b9e7; --coral: #f58e89; --ink: #202020; --muted: #5d5346; --white: #fff;
  --bg: var(--cream); --card: var(--paper); --line: var(--ink); --accent: var(--orange);
  --accent-ink: var(--ink); --ok: var(--green); --bad: #c0392b;
  --bw: 3px; --r: 18px; --pop: 4px 4px 0 var(--ink);
  --display: "Rockwell", "Rockwell Nova", "Roboto Slab", "American Typewriter", Georgia, serif;
  --sans: -apple-system, "Segoe UI", system-ui, sans-serif;
}
[data-theme="mono"] {
  --cream: #fff; --paper: #fff; --orange: #111; --green: #111; --mustard: #e9e9e9; --sky: #f2f2f2;
  --coral: #ddd; --ink: #0a0a0a; --muted: #666; --bg: #fff; --card: #fff; --accent: #0a0a0a;
  --accent-ink: #fff; --ok: #1d7a4f; --bad: #b42318; --bw: 1.5px; --r: 12px; --pop: none;
  --display: -apple-system, "Helvetica Neue", system-ui, sans-serif;
}
[data-theme="mono"] .fox { filter: grayscale(1) contrast(1.1); }
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.5 var(--sans); }
html { overflow-x: hidden; }   /* not on body: that breaks the sticky header */
body { min-height: 100vh; background-image: radial-gradient(rgba(120, 80, 20, .06) 1px, transparent 1px); background-size: 6px 6px; }
[data-theme="mono"] body { background-image: none; }
button, a.btn { font: inherit; color: inherit; cursor: pointer; }
:focus-visible { outline: 3px solid var(--sky); outline-offset: 2px; }
h1, h2, h3, .display { font-family: var(--display); font-weight: 800; letter-spacing: -.01em; }
.wrap { max-width: 780px; margin: 0 auto; padding: 0 16px; }
.demo { background: var(--mustard); color: var(--ink); text-align: center; font: 700 12px var(--sans);
  letter-spacing: .06em; padding: 4px; border-bottom: var(--bw) solid var(--ink); }
header.top { position: sticky; top: 0; z-index: 6; background: var(--bg); border-bottom: var(--bw) solid var(--ink); }
header.top .wrap { display: flex; align-items: center; gap: 10px; height: 60px; }
.mark { font-family: var(--display); font-weight: 900; font-size: 18px; line-height: 1.05; }
.mark b { color: var(--orange); }
.spacer { flex: 1; }
.pulse { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 700;
  border: var(--bw) solid var(--ink); border-radius: 99px; padding: 4px 10px; background: var(--card); white-space: nowrap; }
.pulse i { width: 9px; height: 9px; border-radius: 50%; background: #999; position: relative; }
.pulse i.on { background: var(--green); }
.pulse i.on::after { content: ""; position: absolute; inset: -4px; border-radius: 50%;
  border: 2px solid var(--green); animation: ping 1.8s ease-out infinite; }
@keyframes ping { from { transform: scale(.6); opacity: 1; } to { transform: scale(1.8); opacity: 0; } }
nav.tabs { display: flex; gap: 6px; }
nav.tabs button { border: var(--bw) solid var(--ink); background: var(--card); border-radius: 12px;
  padding: 6px 12px; font-weight: 800; font-family: var(--display); box-shadow: var(--pop); transition: transform .08s; }
nav.tabs button[aria-selected="true"] { background: var(--mustard); }
nav.tabs button:active, .btn:active { transform: translate(3px, 3px); box-shadow: none; }
@media (max-width: 640px) {
  nav.tabs { position: fixed; left: 0; right: 0; bottom: 0; z-index: 7; background: var(--bg);
    border-top: var(--bw) solid var(--ink); padding: 8px 10px calc(8px + env(safe-area-inset-bottom)); justify-content: space-around; }
  nav.tabs button { flex: 1; }
  .mark { font-size: 15px; }
  body.tabbar footer.composer { bottom: 62px; }
  body.tabbar main.view { padding-bottom: 80px; }
}
.btn { border: var(--bw) solid var(--ink); background: var(--accent); color: var(--accent-ink);
  border-radius: 14px; padding: 10px 18px; font-weight: 800; font-family: var(--display);
  box-shadow: var(--pop); text-decoration: none; display: inline-block; transition: transform .08s; }
.btn.alt { background: var(--card); color: var(--ink); }
.btn.green { background: var(--green); color: #fff; }
.btn:disabled { opacity: .5; cursor: default; }
.card { background: var(--card); border: var(--bw) solid var(--ink); border-radius: var(--r); box-shadow: var(--pop); padding: 14px 16px; }
.note { font-size: 13px; color: var(--muted); }
.view[hidden] { display: none !important; }
/* ---- the fox --------------------------------------------------------- */
.fox { display: block; user-select: none; -webkit-user-drag: none; transform-origin: 50% 100%; }
.anim-idle { animation: idle 2.6s ease-in-out infinite; }
.anim-wave { animation: wave 1.4s ease-in-out 2, idle 2.6s ease-in-out 2.8s infinite; }
.anim-think { animation: think 2.2s ease-in-out infinite; transform-origin: 50% 70%; }
.anim-whistle { animation: whistle .32s ease-in-out 5; }
.anim-cheer { animation: cheer .9s cubic-bezier(.3, 1.6, .5, 1) 2; }
.anim-oops { animation: oops .5s ease-in-out 2; }
.anim-pop { animation: pop .45s cubic-bezier(.3, 1.8, .5, 1); }
@keyframes idle { 0%, 100% { transform: translateY(0) scale(1, 1); } 45% { transform: translateY(-4px) scale(.98, 1.03); }
  55% { transform: translateY(-4px) scale(.98, 1.03); } 85% { transform: translateY(0) scale(1.03, .97); } }
@keyframes wave { 0%, 100% { transform: rotate(0); } 20% { transform: rotate(-5deg) scale(1.02, .98); }
  40% { transform: rotate(4deg) scale(.98, 1.03); } 60% { transform: rotate(-3deg); } 80% { transform: rotate(2deg); } }
@keyframes think { 0%, 100% { transform: rotate(0) translateY(0); } 50% { transform: rotate(-6deg) translateY(-2px); } }
@keyframes whistle { 0%, 100% { transform: rotate(0) scale(1); } 25% { transform: rotate(-7deg) scale(1.06, .95); }
  75% { transform: rotate(6deg) scale(.95, 1.06); } }
@keyframes cheer { 0% { transform: translateY(0) scale(1.1, .88); } 40% { transform: translateY(-22px) scale(.92, 1.1); }
  70% { transform: translateY(0) scale(1.12, .86); } 100% { transform: translateY(0) scale(1, 1); } }
@keyframes oops { 0%, 100% { transform: translateX(0); } 25% { transform: translateX(-6px) rotate(-3deg); } 75% { transform: translateX(6px) rotate(3deg); } }
@keyframes pop { 0% { transform: scale(.6); opacity: 0; } 70% { transform: scale(1.06); opacity: 1; } 100% { transform: scale(1); } }
body.typing .fox { animation-play-state: paused !important; }
html.calm *, html.calm *::before, html.calm *::after { animation: none !important; transition: none !important; }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
/* ---- chat -------------------------------------------------------------- */
.hero { display: flex; align-items: flex-end; gap: 14px; padding: 26px 0 6px; }
.hero .fox { width: 168px; flex: none; }
.bubble { position: relative; background: var(--card); border: var(--bw) solid var(--ink); border-radius: 22px;
  padding: 16px 18px; box-shadow: var(--pop); margin-bottom: 70px; }
.bubble::after { content: ""; position: absolute; left: -16px; bottom: 22px; width: 22px; height: 22px;
  background: var(--card); border-left: var(--bw) solid var(--ink); border-bottom: var(--bw) solid var(--ink);
  transform: skewY(30deg) rotate(18deg); }
.bubble h1 { font-size: 27px; line-height: 1.15; margin: 0 0 6px; }
.bubble p { margin: 0; color: var(--muted); }
body.has-msgs .hero { display: none; }
@media (max-width: 520px) { .hero .fox { width: 118px; } .bubble h1 { font-size: 22px; } .bubble { margin-bottom: 40px; } }
#thread { padding: 16px 0 190px; display: flex; flex-direction: column; gap: 14px; }
.msg.new { animation: rise .28s ease-out; }
@keyframes rise { from { transform: translateY(8px); opacity: 0; } to { transform: none; opacity: 1; } }
.msg.user { align-self: flex-end; max-width: 86%; background: var(--sky); border: var(--bw) solid var(--ink);
  border-radius: 18px 18px 4px 18px; padding: 10px 14px; white-space: pre-wrap; font-weight: 500; }
[data-theme="mono"] .msg.user { background: #f2f2f2; }
.msg.bot { display: flex; gap: 10px; align-items: flex-start; max-width: 96%; }
.av { width: 58px; height: 58px; flex: none; border-radius: 50%; border: var(--bw) solid var(--ink); background: var(--mustard);
  overflow: hidden; display: flex; align-items: flex-end; justify-content: center; }
.av .fox { width: 64px; margin-bottom: -4px; }
.av.full { width: 78px; height: auto; border: 0; border-radius: 0; background: none; overflow: visible; }
.av.full .fox { width: 78px; margin: 0; }
@media (max-width: 520px) { .av.full, .av.full .fox { width: 62px; } }
.who { font-size: 12px; color: var(--muted); font-weight: 700; margin-bottom: 3px; }
.body { white-space: pre-wrap; }
.crew { border-radius: var(--r); border: var(--bw) solid var(--ink); background: var(--card); box-shadow: var(--pop); overflow: hidden; min-width: min(460px, 70vw); }
.crew .band { background: repeating-linear-gradient(-45deg, var(--mustard) 0 12px, #f8d978 12px 24px);
  border-bottom: var(--bw) solid var(--ink); padding: 8px 12px; display: flex; align-items: center; gap: 8px; }
[data-theme="mono"] .crew .band { background: #f2f2f2; }
.crew .band.ready { background: var(--green); color: #fff; }
.crew .band.failed, .crew .band.cancelled { background: var(--coral); }
.crew .st { font-family: var(--display); font-weight: 900; font-size: 17px; }
.crew .band .btn { padding: 3px 10px; font-size: 13px; white-space: nowrap; }
@media (max-width: 520px) { .crew { min-width: 0; } .crew .st { font-size: 15px; } .crew .band { flex-wrap: wrap; } }
.crew .inner { padding: 10px 14px 12px; }
.dots i { display: inline-block; width: 7px; height: 7px; margin: 0 2px; border-radius: 50%; background: var(--ink); animation: bounce 1s infinite; }
.dots i:nth-child(2) { animation-delay: .15s; } .dots i:nth-child(3) { animation-delay: .3s; }
@keyframes bounce { 0%, 80%, 100% { transform: translateY(0); } 40% { transform: translateY(-6px); } }
footer.composer { position: fixed; left: 0; right: 0; bottom: 0; z-index: 5; padding: 20px 0 12px;
  background: linear-gradient(transparent, var(--bg) 26%); }
form.ask { display: flex; gap: 8px; background: var(--white); border: var(--bw) solid var(--ink);
  border-radius: 20px; padding: 6px; box-shadow: var(--pop); }
form.ask:focus-within { outline: 3px solid var(--sky); outline-offset: 3px; }
form.ask textarea { flex: 1; border: 0; background: transparent; resize: none; font: inherit; color: var(--ink);
  padding: 9px 10px; min-height: 46px; max-height: 160px; outline: none; }
#toast { position: fixed; left: 50%; top: 74px; z-index: 30; max-width: calc(100vw - 24px); white-space: nowrap; font-size: 15px; display: none; align-items: center; gap: 10px;
  transform: translateX(-50%); background: var(--green); color: #fff; border: var(--bw) solid var(--ink);
  border-radius: 18px; padding: 8px 16px 8px 8px; font-family: var(--display); font-weight: 900; box-shadow: var(--pop); cursor: pointer; }
#toast img { width: 40px; }
/* ---- map --------------------------------------------------------------- */
.maphead { display: flex; align-items: flex-end; gap: 10px; padding: 18px 0 8px; }
.maphead .fox { width: 104px; }
.maphead h2 { margin: 0; font-size: 26px; }
svg.map { width: 100%; height: auto; display: block; border: var(--bw) solid var(--ink); border-radius: var(--r);
  background: #bfe3f2; box-shadow: var(--pop); }
[data-theme="mono"] svg.map { background: #f4f4f4; }
.land { fill: #f3dfae; stroke: var(--ink); stroke-width: 3; stroke-linejoin: round; }
[data-theme="mono"] .land { fill: #fff; }
.grid { stroke: rgba(32, 32, 32, .12); stroke-dasharray: 3 7; }
.trail { fill: none; stroke: var(--orange); stroke-width: 3; stroke-dasharray: 8 8; animation: march 1.6s linear infinite; }
@keyframes march { to { stroke-dashoffset: -32; } }
.cloud { fill: #fff; stroke: var(--ink); stroke-width: 2.5; animation: drift 26s linear infinite alternate; }
@keyframes drift { from { transform: translateX(-30px); } to { transform: translateX(40px); } }
.camp-ring { fill: none; stroke: var(--green); stroke-width: 3; transform-box: fill-box; transform-origin: center; animation: camp 2.2s ease-out infinite; }
@keyframes camp { from { transform: scale(.4); opacity: 1; } to { transform: scale(2.2); opacity: 0; } }
table.regions { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 14px; }
table.regions th, table.regions td { text-align: left; padding: 7px 6px; border-bottom: 2px dashed rgba(32, 32, 32, .2); }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0; }
.badge { border: var(--bw) solid var(--ink); border-radius: 99px; padding: 5px 12px; background: var(--mustard); font-weight: 800; font-size: 13px; }
/* ---- gear -------------------------------------------------------------- */
.gearhead { display: flex; align-items: flex-end; gap: 10px; padding: 18px 0 8px; }
.gearhead .fox { width: 104px; } .gearhead h2 { margin: 0; font-size: 26px; }
.gears { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
.gear h3 { margin: 0 0 4px; font-size: 17px; }
.gear.this { background: #fff3c4; }
.tag { display: inline-block; font-size: 11px; font-weight: 800; border: 2px solid var(--ink); border-radius: 99px; padding: 1px 8px; margin-right: 4px; background: var(--white); }
.tag.on { background: var(--green); color: #fff; } .tag.wait { background: var(--mustard); }
.steps { list-style: none; padding: 0; margin: 14px 0 0; display: flex; flex-direction: column; gap: 9px; }
.steps li { display: flex; gap: 10px; align-items: center; color: var(--muted); font-weight: 600; }
.steps .ic { width: 26px; height: 26px; border-radius: 50%; border: var(--bw) solid var(--ink); background: var(--white);
  display: inline-flex; align-items: center; justify-content: center; font-size: 12px; flex: none; font-weight: 900; }
.steps li.done { color: var(--ink); } .steps li.done .ic { background: var(--green); color: #fff; }
.steps li.now { color: var(--ink); } .steps li.now .ic { background: var(--mustard); animation: pop .5s; }
.steps li.err { color: var(--bad); } .steps li.err .ic { background: var(--coral); }
.bar { height: 14px; border: var(--bw) solid var(--ink); border-radius: 99px; overflow: hidden; margin-top: 6px; background: var(--white); }
.bar i { display: block; height: 100%; width: 0; transition: width .4s;
  background: repeating-linear-gradient(-45deg, var(--orange) 0 10px, #f79a55 10px 20px); background-size: 28px 28px; animation: barber 1s linear infinite; }
@keyframes barber { to { background-position: 28px 0; } }
details.log pre { background: var(--white); border: 2px solid var(--ink); border-radius: 10px; padding: 10px;
  font-size: 12px; white-space: pre-wrap; max-height: 240px; overflow: auto; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
"""

# shared page script: status, theme/motion, tabs, chat, map, gear. Model text is
# always set with textContent (never innerHTML).
APP_JS = r"""
const $ = (s) => document.querySelector(s);
const fox = (pose) => '/static/fox/' + pose + '.webp';
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
};
// read fresh every time: on a device's first join the id is created AFTER this page script runs
const devId = () => { try { return localStorage.getItem('qm_dev') || ''; } catch (e) { return ''; } };
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
// ---- theme + motion -----------------------------------------------------
function applyLook() {
  document.documentElement.dataset.theme = store.get('ndc_theme', 'frontier');
  document.documentElement.classList.toggle('calm', !!store.get('ndc_calm', false));
  const t = $('#set-theme'); if (t) t.textContent = store.get('ndc_theme', 'frontier') === 'frontier' ? 'Switch to monochrome' : 'Switch to full color';
  const m = $('#set-motion'); if (m) m.textContent = store.get('ndc_calm', false) ? 'Turn animations on' : 'Calm mode (no animations)';
}
window.toggleTheme = () => { store.set('ndc_theme', store.get('ndc_theme', 'frontier') === 'frontier' ? 'mono' : 'frontier'); applyLook(); };
window.toggleCalm = () => { store.set('ndc_calm', !store.get('ndc_calm', false)); applyLook(); };
applyLook();
// ---- status -------------------------------------------------------------
let ST = null;
async function refresh() {
  try { ST = await (await fetch('/friends/status?dev=' + encodeURIComponent(devId()), { cache: 'no-store' })).json(); }
  catch (e) { ST = null; }
  const c = ST && ST.counts;
  const p = $('#pulse');
  if (p) p.innerHTML = c ? `<i class="${c.online ? 'on' : ''}"></i>${c.online} friend${c.online === 1 ? '' : 's'}` : '<i></i>offline';
  if (ST && ST.demo) document.querySelectorAll('.demo').forEach((d) => { d.style.display = 'block'; });
  paintMap(); paintGear();
}
setInterval(refresh, 4000);
// ---- tabs ---------------------------------------------------------------
window.showTab = (name) => {
  if (!document.getElementById('v-' + name)) name = 'chat';
  for (const v of document.querySelectorAll('main.view')) v.hidden = v.id !== 'v-' + name;
  for (const b of document.querySelectorAll('nav.tabs button')) b.setAttribute('aria-selected', String(b.dataset.tab === name));
  const comp = $('footer.composer'); if (comp) comp.style.display = name === 'chat' ? '' : 'none';
  if (location.hash !== '#' + name) history.replaceState(null, '', location.search + '#' + name);
  window.scrollTo(0, 0); paintMap(); paintGear();
};
// ---- chat ---------------------------------------------------------------
let CONV = store.get('ndc_conv2', null);
if (!CONV) CONV = { id: Math.random().toString(36).slice(2, 10), version: 0, msgs: [] };
const save = () => store.set('ndc_conv2', CONV);
function crewText(m) {
  const age = (Date.now() - (m.t0 || 0)) / 1000;
  const live = m.status === 'queued' || m.status === 'processing';
  if (live && age < 2.5) return 'Calling in the crew!';   // the escalation moment, even if a slot is free
  if (m.status === 'queued') return 'Your friends are on it!' + (m.queue_position ? ` (#${m.queue_position} in line)` : '');
  if (m.status === 'processing') return 'The crew is working…';
  if (m.status === 'ready') return 'The crew figured it out!';
  if (m.status === 'failed') return 'The trail got bumpy. Let’s try again.';
  if (m.status === 'cancelled') return 'Called off.';
  return m.status;
}
function poseFor(m) {
  if (m.status === 'failed') return ['surprised', 'anim-oops'];
  if (m.mode === 'heavy') {
    const live = m.status === 'queued' || m.status === 'processing';
    if (live && (Date.now() - (m.t0 || 0)) < 2500) return ['calling', 'anim-whistle'];
    if (live) return ['map', 'anim-think'];
    if (m.status === 'ready') return ['complete', 'anim-cheer'];
    return ['clever', ''];
  }
  if ((m.status === 'queued' || m.status === 'processing') && !m.content) return ['thinking', 'anim-think'];
  return ['happy', 'anim-pop'];   // talking as soon as words arrive
}
// Messages are built once and then updated in place: rebuilding on every poll
// replayed the fade-in on every bubble and restarted the fox's loop (flicker).
const nodes = new Map();   // message key -> its DOM parts
function mk(tag, cls, parent) { const e = document.createElement(tag); if (cls) e.className = cls; if (parent) parent.appendChild(e); return e; }
function build(m) {
  const p = { el: mk('div', 'msg new ' + (m.role === 'user' ? 'user' : 'bot')) };
  if (m.role === 'user') return p;
  p.av = mk('div', 'av', p.el); p.img = mk('img', 'fox', p.av);
  const col = mk('div', '', p.el); col.style.minWidth = '0';
  p.who = mk('div', 'who', col);
  p.card = mk('div', 'crew', col);
  p.band = mk('div', 'band', p.card); p.st = mk('span', 'st', p.band);
  p.dots = mk('span', 'dots', p.band); p.dots.innerHTML = '<i></i><i></i><i></i>';
  mk('span', 'spacer', p.band);
  p.off = mk('button', 'btn alt', p.band); p.off.textContent = 'Call off';
  p.off.onclick = () => fetch('/jobs/' + m.job + '/cancel', { method: 'POST' });
  p.inner = mk('div', 'inner', p.card);
  p.cnote = mk('div', 'note', p.inner); p.stale = mk('div', 'note', p.inner);
  p.stale.textContent = 'Started before your later messages; it answers the earlier question.';
  p.think = mk('div', 'note', col); p.think.innerHTML = 'Scout’s thinking… <span class="dots"><i></i><i></i><i></i></span>';
  p.body = mk('div', 'body', col);
  p.lnote = mk('div', 'note', col);
  p.err = mk('div', 'note', col);
  p.retry = mk('button', 'btn alt retry', col); p.retry.style.marginTop = '6px'; p.retry.textContent = 'Try again';
  p.retry.onclick = () => retry(m);
  return p;
}
const show = (e, on) => { e.style.display = on ? '' : 'none'; };
function update(m, p, isLast) {
  if (m.role === 'user') { if (p.el.textContent !== m.content) p.el.textContent = m.content; return; }
  p.el.id = 'j-' + (m.job || '');
  const [pose, anim] = poseFor(m);
  const want = 'fox' + (isLast && anim ? ' ' + anim : '');
  if (p.pose !== pose) {
    p.pose = pose; p.img.src = fox(pose); p.img.alt = 'Scout the fox, ' + pose;
    p.av.className = 'av' + (['calling', 'map', 'complete', 'rally'].includes(pose) ? ' full' : '');
    p.img.className = want;
  } else if (!isLast && p.img.className !== 'fox') p.img.className = 'fox';
  const heavy = m.mode === 'heavy', live = m.status === 'queued' || m.status === 'processing';
  p.who.textContent = heavy ? 'Scout + the crew · ' + (m.model || '') + ' · Preview' : 'Scout' + (m.model ? ' · ' + m.model : '');
  show(p.card, heavy);
  if (heavy) {
    p.band.className = 'band ' + (m.status || '');
    p.st.textContent = crewText(m);
    show(p.dots, live); show(p.off, live);
    p.cnote.textContent = m.note || ''; show(p.cnote, !!m.note);
    show(p.stale, m.version < CONV.version - 1 && m.status !== 'ready');
    if (p.body.parentNode !== p.inner) { p.inner.appendChild(p.body); p.body.style.marginTop = '8px'; }
  } else if (p.body.parentNode === p.inner) { p.lnote.before(p.body); p.body.style.marginTop = ''; }
  show(p.think, !heavy && live && !m.content);
  if (p.body.textContent !== (m.content || '')) p.body.textContent = m.content || '';
  show(p.body, !!m.content);
  p.lnote.textContent = m.note || ''; show(p.lnote, !heavy && m.status === 'ready' && !!m.note);
  const errHome = heavy ? p.inner : p.retry.parentNode;
  if (p.err.parentNode !== errHome) { if (heavy) p.inner.appendChild(p.err); else p.retry.before(p.err); }
  p.err.textContent = m.status === 'failed' ? (heavy ? '' : 'The trail got bumpy. ') + (m.error || '') : '';
  show(p.err, m.status === 'failed'); show(p.retry, m.status === 'failed');
}
function render() {
  const th = $('#thread'); if (!th) return;
  document.body.classList.toggle('has-msgs', CONV.msgs.length > 0);
  const lastBot = [...CONV.msgs].reverse().find((m) => m.role !== 'user');
  const keep = new Set();
  CONV.msgs.forEach((m, i) => {
    if (!m.key) m.key = Math.random().toString(36).slice(2, 10);
    keep.add(m.key);
    let p = nodes.get(m.key);
    if (!p) { p = build(m); nodes.set(m.key, p); }
    if (th.children[i] !== p.el) th.insertBefore(p.el, th.children[i] || null);
    update(m, p, m === lastBot);
  });
  for (const [k, p] of nodes) if (!keep.has(k)) { p.el.remove(); nodes.delete(k); }
}
function toast(text, jobId) {
  const t = $('#toast'); if (!t) return;
  t.innerHTML = `<img class="fox anim-cheer" src="${fox('complete')}" alt="">` + esc(text); t.style.display = 'flex';
  const hb = document.querySelector('header.top').getBoundingClientRect().bottom;   // sit just under the header
  t.style.top = Math.max(8, hb + 8) + 'px';
  t.onclick = () => { showTab('chat'); const el = document.getElementById('j-' + jobId); if (el) el.scrollIntoView({ behavior: 'smooth' }); t.style.display = 'none'; };
  clearTimeout(toast.h); toast.h = setTimeout(() => { t.style.display = 'none'; }, 6500);
}
async function poll(m) {
  for (;;) {
    let j;
    try {
      const r = await fetch('/jobs/' + m.job, { cache: 'no-store' });
      if (r.status === 404) { m.status = 'failed'; m.error = 'The host restarted and lost this job.'; break; }
      j = await r.json();
    } catch (e) { await new Promise((r) => setTimeout(r, 2000)); continue; }
    const was = m.status;
    Object.assign(m, { status: j.status, content: j.text, model: j.model || m.model, error: j.error, note: j.note, queue_position: j.queue_position });
    render(); if (m.mode !== 'heavy') window.scrollTo(0, document.body.scrollHeight);
    if (['ready', 'failed', 'cancelled'].includes(j.status)) {
      if (m.mode === 'heavy' && j.status === 'ready' && was !== 'ready') toast('The crew figured it out!', m.job);
      break;
    }
    await new Promise((r) => setTimeout(r, m.mode === 'heavy' ? 900 : 300));
  }
  save(); render();
}
function historyBefore(i) {
  return CONV.msgs.slice(0, i).filter((m) => m.role === 'user' || (m.status === 'ready' && m.content))
    .map((m) => ({ role: m.role === 'user' ? 'user' : 'assistant', content: m.content }));
}
async function ask(m, history) {
  try {
    const r = await fetch('/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-NDC-Device': devId() },
      body: JSON.stringify({ mode: 'auto', messages: history, conversation_id: CONV.id, context_version: CONV.version }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    Object.assign(m, { job: j.id, model: j.model, status: j.status, mode: j.mode, note: j.note, t0: Date.now() });
    save(); render(); poll(m);
  } catch (e) { m.status = 'failed'; m.error = e.message; save(); render(); }
}
async function send(text) {
  CONV.version += 1;
  CONV.msgs.push({ role: 'user', content: text });
  const m = { role: 'bot', mode: 'light', status: 'queued', content: '', version: CONV.version, t0: Date.now() };
  CONV.msgs.push(m);
  const h = historyBefore(CONV.msgs.length - 1);
  save(); render(); window.scrollTo(0, document.body.scrollHeight);
  ask(m, h);
}
function retry(m) {
  const h = historyBefore(CONV.msgs.indexOf(m));
  Object.assign(m, { status: 'queued', content: '', error: '', mode: 'light', t0: Date.now() }); render(); ask(m, h);
}
window.newChat = () => { CONV = { id: Math.random().toString(36).slice(2, 10), version: 0, msgs: [] }; save(); render(); };
function wireComposer() {
  const f = $('#ask'), ta = $('#prompt'); if (!f) return;
  let idle;
  ta.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); f.requestSubmit(); } });
  ta.addEventListener('input', () => {
    ta.style.height = 'auto'; ta.style.height = Math.min(160, ta.scrollHeight) + 'px';
    document.body.classList.add('typing'); clearTimeout(idle); idle = setTimeout(() => document.body.classList.remove('typing'), 1200);
  });
  f.addEventListener('submit', (ev) => { ev.preventDefault(); const t = ta.value.trim(); if (!t) return; ta.value = ''; ta.style.height = 'auto'; send(t); });
}
// ---- map ----------------------------------------------------------------
const SPOTS = { 'na-west': [170, 135], 'na-east': [292, 205], 'sa': [292, 370], 'europe': [500, 115],
  'africa': [520, 260], 'asia': [720, 150], 'oceania': [840, 360] };
function paintMap() {
  const box = $('#mapbox'); if (!box || $('#v-map').hidden) return;
  if (!ST) { box.innerHTML = '<div class="card">Can’t reach the camp right now. The map needs the host to be running.</div>'; return; }
  const regs = ST.regions || [];
  let marks = '', trail = '', rows = '';
  const placed = regs.map((r, i) => ({ r, xy: SPOTS[r.spot] || [430 + i * 40, 455] }));
  placed.forEach(({ r, xy }, i) => {
    const [x, y] = xy;
    marks += `<g aria-hidden="true"><circle class="camp-ring" cx="${x}" cy="${y}" r="14" style="animation-delay:${i * .4}s"/>` +
      `<path d="M${x - 16} ${y + 10} L${x} ${y - 16} L${x + 16} ${y + 10} Z" fill="${r.you ? '#f47a27' : '#2d7b4c'}" stroke="#202020" stroke-width="3" stroke-linejoin="round"/>` +
      `<path d="M${x - 4} ${y + 10} L${x} ${y} L${x + 4} ${y + 10} Z" fill="#202020"/>` +
      `<text x="${x}" y="${y + 30}" text-anchor="middle" font-family="Rockwell, Georgia, serif" font-weight="800" font-size="15" fill="#202020" stroke="#fff1d4" stroke-width="4" paint-order="stroke">${esc(r.name)}${r.you ? ' (you)' : ''}</text></g>`;
    rows += `<tr><td>${esc(r.name)}${r.you ? ' <span class="tag on">you</span>' : ''}${SPOTS[r.spot] ? '' : ' <span class="note">(area not set)</span>'}</td><td>${esc(r.online)}</td><td>${esc(r.available)}</td><td>${esc(r.active)}</td></tr>`;
  });
  if (ST.demo && placed.length > 1) trail = `<path class="trail" d="${placed.map(({ xy }, i) => (i ? 'L' : 'M') + xy[0] + ' ' + xy[1]).join(' ')}"/>`;
  const s = ST.since || {};
  box.innerHTML = `<svg class="map" viewBox="0 0 1000 500" role="img" aria-label="Map of crew camps; the table below lists the same numbers">
    ${[100, 200, 300, 400].map((y) => `<line class="grid" x1="0" y1="${y}" x2="1000" y2="${y}"/>`).join('')}
    ${[200, 400, 600, 800].map((x) => `<line class="grid" x1="${x}" y1="0" x2="${x}" y2="500"/>`).join('')}
    <path class="land" d="M120,90 C180,58 300,60 335,108 C352,150 300,170 292,210 C282,250 242,262 222,300 C206,280 190,250 160,232 C118,202 88,150 120,90 Z"/>
    <path class="land" d="M262,302 C302,300 334,332 322,382 C312,430 282,472 266,470 C254,430 240,382 246,340 Z"/>
    <path class="land" d="M452,88 C492,68 542,78 552,110 C542,140 502,152 472,142 C450,132 440,110 452,88 Z"/>
    <path class="land" d="M472,170 C532,160 582,190 582,240 C582,300 542,360 516,382 C490,342 470,300 460,250 C450,210 450,180 472,170 Z"/>
    <path class="land" d="M562,80 C652,50 802,60 882,100 C902,140 852,172 822,200 C782,232 722,222 682,242 C642,252 602,212 582,172 C562,142 546,110 562,80 Z"/>
    <path class="land" d="M792,330 C832,310 882,320 892,350 C897,380 862,402 822,396 C792,390 776,356 792,330 Z"/>
    <g class="cloud"><ellipse cx="380" cy="60" rx="34" ry="14"/><ellipse cx="404" cy="52" rx="22" ry="13"/></g>
    <g class="cloud" style="animation-duration:34s"><ellipse cx="660" cy="300" rx="30" ry="12"/><ellipse cx="682" cy="293" rx="18" ry="11"/></g>
    <g transform="translate(935 430)" aria-hidden="true"><circle r="34" fill="#fff1d4" stroke="#202020" stroke-width="3"/>
      <path d="M0 -28 L7 0 L0 28 L-7 0 Z" fill="#f47a27" stroke="#202020" stroke-width="2"/><text y="-36" text-anchor="middle" font-weight="900" font-size="14">N</text></g>
    ${trail}${marks}</svg>
    <table class="regions"><caption class="sr">Camps</caption><thead><tr><th>Camp</th><th>Online</th><th>Available</th><th>Computing</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="note">Camps are coarse areas, never a home address. Counts under 3 show as “fewer than 3” so no single household stands out.
      Lines between camps appear only when real links exist. Updated ${Math.max(0, Math.round(Date.now() / 1000 - ST.at))}s ago.</p>
    <div class="badges">${s.crew_jobs ? `<span class="badge">🏕 Crew solved ${s.crew_jobs} job${s.crew_jobs === 1 ? '' : 's'}</span>` : ''}
      ${s.crew_words ? `<span class="badge">✍ ${s.crew_words} words from the crew</span>` : ''}
      ${s.scout_jobs ? `<span class="badge">🦊 Scout answered ${s.scout_jobs}</span>` : ''}
      ${s.crew_jobs || s.scout_jobs ? '<span class="note" style="align-self:center">since this camp opened</span>' : ''}</div>`;
}
// ---- gear ---------------------------------------------------------------
function paintGear() {
  const box = $('#gearbox'); if (!box || $('#v-gear').hidden) return;
  if (!ST) { box.innerHTML = '<div class="card">Can’t reach the camp right now.</div>'; return; }
  const me = ST.me || {};
  const cards = (ST.gear || []).map((d) => {
    const tag = d.state === 'serving' ? '<span class="tag on">helping</span>' : d.state === 'standby' ? '<span class="tag wait">standing by</span>' : '<span class="tag">missing</span>';
    return `<div class="card gear ${d.this ? 'this' : ''}"><h3>${esc(d.name)}${d.this ? ' · this device' : ''}</h3>${tag}` +
      `<div class="note" style="margin-top:6px">${d.layers ? 'Carries layers ' + d.layers.join('–') + ' of the crew model' : 'No assignment right now'}` +
      `${d.kind ? '<br>' + esc(d.kind) : ''}${d.ms_per_layer && d.ms_per_layer < 1e5 ? ' · ' + d.ms_per_layer + ' ms per layer' : ''}` +
      `<br>Verified work: ${d.work || 0} piece${d.work === 1 ? '' : 's'}</div></div>`;
  }).join('');
  box.innerHTML = `<div class="card" style="margin-bottom:14px"><b>${me.eligible ? 'You can use the crew' : 'You can’t use the crew yet'}</b>
      <div class="note">${esc(me.why || '')}</div>
      ${me.eligible ? '' : '<a class="btn green" style="margin-top:10px" href="/worker' + location.search + '">Join the crew</a>'}</div>
    <div class="gears">${cards || '<div class="card">No devices in the crew yet.</div>'}
      ${ST.host_layers ? `<div class="card gear"><h3>Host Mac</h3><span class="tag on">helping</span><div class="note" style="margin-top:6px">Carries ${ST.host_layers} layers and runs the camp</div></div>` : ''}</div>
    <div class="card" style="margin-top:14px"><b>Models</b><div class="note">Scout: ${esc(ST.scout.model || 'off')} — ${ST.scout.available ? 'ready' : esc(ST.scout.why)}<br>
      Crew: ${esc(ST.crew.model)} (Preview; the 235B is the goal, not live yet) — ${ST.crew.available ? 'ready' : esc(ST.crew.why)}<br>
      Scout calls the crew for requests of ${ST.route.min_words}+ words or ones asking for deeper work (${esc(ST.route.keywords.slice(0, 6).join(', '))}…).
      Say “ask the crew” or “just you, Scout” to steer it.</div></div>
    <div class="card" style="margin-top:14px"><b>Settings</b><div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px">
      <button class="btn alt" id="set-theme" onclick="toggleTheme()"></button><button class="btn alt" id="set-motion" onclick="toggleCalm()"></button>
      <button class="btn alt" id="set-newchat" onclick="newChat();showTab('chat')">Start a new chat</button></div></div>`;
  applyLook();
}
"""

HEADER = r"""
<header class="top"><div class="demo" style="display:none">DEMO DATA — devices, camps and counts on this page are made up</div><div class="wrap">
  <div class="mark">No Data Centers,<br><b>Just Friends</b></div>
  <div class="spacer"></div>
  <span class="pulse" id="pulse" aria-live="polite"><i></i>…</span>
  <nav class="tabs" aria-label="Sections">
    <button data-tab="chat" onclick="showTab('chat')" aria-selected="true">Chat</button>
    <button data-tab="map" onclick="showTab('map')" aria-selected="false">Map</button>
    <button data-tab="gear" onclick="showTab('gear')" aria-selected="false">Gear</button>
  </nav>
</div></header>
<div id="toast" role="status" aria-live="polite"></div>
"""

VIEWS_MAP_GEAR = r"""
<main class="view wrap" id="v-map" hidden>
  <div class="maphead"><img class="fox anim-idle" src="/static/fox/map.webp" alt="Scout reading a map"><div>
    <h2>The Frontier</h2><div class="note">Where the crew is camped right now.</div></div></div>
  <div id="mapbox"></div>
</main>
<main class="view wrap" id="v-gear" hidden>
  <div class="gearhead"><img class="fox anim-idle" src="/static/fox/rally.webp" alt="Scout rallying friends"><div>
    <h2>My gear</h2><div class="note">The devices in this crew and what they're carrying.</div></div></div>
  <div id="gearbox"></div>
</main>
"""

COMPOSER = r"""
<footer class="composer"><div class="wrap">
  <form class="ask" id="ask" autocomplete="off">
    <label class="sr" for="prompt">Message Scout</label>
    <textarea id="prompt" rows="1" placeholder="Ask Scout anything" enterkeyhint="send"></textarea>
    <button class="btn" type="submit">Send</button>
  </form>
</div></footer>
"""

BOOT = r"""
wireComposer(); render(); refresh();
for (const m of CONV.msgs) if (m.job && (m.status === 'queued' || m.status === 'processing')) poll(m);
document.body.classList.add('tabbar');
showTab((location.hash || '#chat').slice(1).replace(/[^a-z]/g, '') || 'chat');
"""

HOME_PAGE = (r"""<!doctype html>
<html lang="en" data-theme="frontier"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>No Data Centers, Just Friends</title><style>""" + CSS + r"""</style></head>
<body>""" + HEADER + r"""
<main class="view wrap" id="v-chat">
  <section class="hero">
    <img class="fox anim-wave" src="/static/fox/hero.webp" alt="Scout the fox tipping his hat">
    <div class="bubble"><h1>Hey, friend. What do we want to compute today?</h1>
      <p>I'm Scout. I'll answer quick things myself and call in the crew for the big stuff.</p></div>
  </section>
  <div id="thread" aria-live="polite"></div>
</main>""" + VIEWS_MAP_GEAR + COMPOSER + r"""
<script>""" + APP_JS + BOOT + r"""</script></body></html>""")

WORKER_PAGE = (r"""<!doctype html>
<html lang="en" data-theme="frontier"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Join the crew — No Data Centers, Just Friends</title><style>""" + CSS + r"""</style></head>
<body>""" + HEADER + r"""
<main class="view wrap" id="v-chat">
  <div class="gearhead"><img class="fox anim-idle" id="joinfox" src="/static/fox/rally.webp" alt="Scout rallying friends"><div>
    <h2>Join the crew</h2><div class="note">This device carries a slice of the crew's model while this tab stays open and on screen.</div></div></div>
  <div class="card" id="onboard">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><b id="me">This device</b>
      <a href="#" id="rename" class="note">rename</a><span class="spacer"></span><span class="note" id="awake"></span></div>
    <div id="consent" style="display:none;margin-top:10px">
      <p class="note" style="margin:0 0 10px">Joining downloads a few hundred MB of model layers to this device and uses its GPU while
        this page is open. Using the crew for your own questions requires helping it. Leave any time by closing the tab.</p>
      <button class="btn green" id="joinbtn">Join the crew</button>
    </div>
    <ol class="steps" id="steps">
      <li data-k="connect"><span class="ic">1</span><span>Say hi to the camp</span></li>
      <li data-k="check"><span class="ic">2</span><span>Checking your gear</span></li>
      <li data-k="assign"><span class="ic">3</span><span id="assign-t">Getting a trail assignment</span></li>
      <li data-k="download"><span class="ic">4</span><span style="flex:1">Packing supplies <span id="dl-t" class="note"></span>
        <div class="bar" id="dl-bar" style="display:none"><i id="dl-i"></i></div></span></li>
      <li data-k="ready"><span class="ic">5</span><span>Ready to help</span></li>
      <li data-k="work"><span class="ic">6</span><span id="work-t">Helping the crew</span></li>
    </ol>
    <p class="note" id="nowline" aria-live="polite" style="margin:12px 0 0"></p>
    <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap"><button class="btn alt" onclick="clearSaved()">Remove saved layers</button></div>
    <details class="log" style="margin-top:10px"><summary class="note">Details</summary><pre id="log">idle</pre></details>
  </div>
  <div id="thread" aria-live="polite"></div>
</main>""" + VIEWS_MAP_GEAR + COMPOSER + r"""
<script>""" + APP_JS + BOOT + r"""</script>
<script type="module">
import { startWorkerPage, clearSavedSlices } from '/shader.js';
const $ = (s) => document.querySelector(s);
const ORDER = ['connect', 'check', 'assign', 'download', 'ready', 'work'];
const lines = [];
function setFox(pose, anim) {
  const f = $('#joinfox'); if (!f || f.dataset.pose === pose) return;
  f.dataset.pose = pose; f.src = '/static/fox/' + pose + '.webp'; f.className = 'fox ' + (anim || 'anim-idle');
}
function step(k, cls) {   // mark k as now/err; everything before it done
  const i = ORDER.indexOf(k);
  for (const li of document.querySelectorAll('#steps li')) {
    const j = ORDER.indexOf(li.dataset.k);
    li.className = j < i ? 'done' : j === i ? (cls || 'now') : '';
  }
}
// Each step is keyed off a real line the engine prints (mesh/webbk.py), never a timer.
function say(s, cls) {
  const plain = String(s).replace(/<[^>]+>/g, '');
  lines.push(plain); $('#log').textContent = lines.slice(-40).join('\n');
  let m;
  if (plain.startsWith('connecting as')) { step('connect'); setFox('front', 'anim-idle'); }
  else if (plain === 'connected to coordinator') step('check');
  else if (plain.startsWith('measuring this device')) { step('check'); setFox('thinking', 'anim-think'); }
  else if ((m = plain.match(/^assigned "([^"]*)" — layers (\d+):(\d+)/))) {
    step('download'); setFox('map', 'anim-think'); $('#assign-t').textContent = `Assigned layers ${m[2]}–${m[3]} of the crew model`;
  }
  else if (plain.startsWith('checking saved layers')) step('download');
  else if ((m = plain.match(/^downloading (\d+)\/(\d+) MB/))) {
    step('download'); const got = +m[1], tot = +m[2];
    $('#dl-t').textContent = `${got} / ${tot} MB`; $('#dl-bar').style.display = 'block';
    $('#dl-i').style.width = (tot ? Math.min(100, 100 * got / tot) : 0) + '%';
  }
  else if (plain.startsWith('using saved layers')) { step('download'); $('#dl-t').textContent = 'already packed on this device'; }
  else if (/^layers \d+:\d+ ready on this device/.test(plain)) { step('ready'); setFox('clever', 'anim-pop'); }
  else if (/^forward #\S+ done/.test(plain)) { step('work'); setFox('complete', 'anim-cheer'); $('#work-t').textContent = 'Helping the crew — working now'; }
  else if (plain.startsWith('no free seat')) { step('assign', 'now'); $('#assign-t').textContent = 'The crew is full right now; checking again shortly'; }
  else if (plain.startsWith('tab backgrounded')) { $('#work-t').textContent = 'Paused: this tab is in the background'; }
  else if (plain.startsWith('host gone') || plain.startsWith('lost touch')) { step('connect', 'err'); setFox('surprised', 'anim-oops'); }
  else if (plain.startsWith('GPU device lost') || plain.startsWith('worker stopped')) { step('ready', 'err'); setFox('surprised', 'anim-oops'); }
  if (plain.startsWith('screen kept on')) $('#awake').textContent = '☀ screen stays on';
  else if (plain.includes('keep this screen on') || plain.includes('could not keep the screen on')) $('#awake').textContent = 'screen may sleep';
  const err = document.querySelector('#steps li.err');
  if (plain.startsWith('host gone') || plain.startsWith('lost touch')) $('#nowline').textContent = 'Lost touch with the camp. Reconnecting by itself; keep this tab open.';
  else if (plain.startsWith('GPU device lost') || plain.startsWith('worker stopped')) $('#nowline').textContent = 'This device hit a problem running its slice (' + plain + '). It will retry with a smaller load.';
  else if (!err && !/^<-|^forward #|screen kept on|keep this screen on|keep the screen on/.test(plain)) $('#nowline').textContent = plain;
}
let page = null;
function go() {
  $('#consent').style.display = 'none';
  try { localStorage.setItem('ndc_joined', '1'); } catch (e) {}
  if (page) { page.go(); return; }
  page = startWorkerPage({ say, reload: () => location.reload() });
  $('#me').textContent = 'This device: ' + page.name;
}
window.clearSaved = () => clearSavedSlices(say);
$('#rename').addEventListener('click', (ev) => {
  ev.preventDefault();
  const now = ($('#me').textContent || '').replace('This device: ', '');
  const typed = (prompt('Name this device (e.g. iPhone 11 Pro, iPad 8):', now) || '').trim();
  if (!typed) return;
  try { localStorage.setItem('qm_name', typed.slice(0, 32)); } catch (e) {}
  location.reload();
});
// A device that has joined before rejoins by itself (hands-off fleet); a new one
// asks first. The tap also lets iOS grant the screen wake lock.
let joined = false;
try { joined = !!(localStorage.getItem('ndc_joined') || localStorage.getItem('qm_dev')); } catch (e) {}
if (!new URLSearchParams(location.search).get('token')) {
  // the host only accepts devices that came through its invite link (?token=...)
  $('#consent').style.display = 'none';
  $('#nowline').innerHTML = '<b>This join link is missing its invite code.</b> Open the join link the host shared ' +
    '(it ends in <code>?token=…</code>), or ask whoever runs the camp to send it again.';
  step('connect', 'err'); setFox('surprised', 'anim-oops');
} else if (joined) go();
else { $('#consent').style.display = 'block'; $('#joinbtn').onclick = go; }
</script></body></html>""")
