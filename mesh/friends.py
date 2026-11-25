"""No Data Centers, Just Friends -- UI V2, "Fox Scout" (2026-11-20).

One assistant, one chat. Scout (a small local model on the host) answers what it
can; when a request looks like deep work it CALLS IN THE CREW (the pooled model)
on its own -- no mode switch. The routing rule is tunable (env, below), every
crew card says why it was called, and typing "ask the crew" / "just you, Scout"
corrects it in plain words.

Using the crew (the shared network) requires contributing: the asking device must
be in the pool and have answered real work (forwards). The host Mac always counts.
NODATACENTERSJUSTFRIENDS_OPEN_CREW=1 turns the check off for development.

    /                 the app: device check (first visit), home, chats + projects,
                      the prompt-builder, map, gear (pages in friends_ui.py)
    /worker           the same app, opened on the device check
    /scout/plan       Scout answers, or build a brief for the crew?
    /scout/clarify    the next clarifying question, or the finished brief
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

from .jobs import Cancelled, JobBoard

HISTORY = 12                       # messages of context sent with each request
MIN_CLUSTER = 3                    # map: counts below this show as "fewer than 3"
FOX_DIR = Path(__file__).parent / "static" / "fox"
SHARE_PNGS = {"icon-32.png", "icon-180.png", "icon-512.png", "share.png"}
FOX = {p.stem for p in FOX_DIR.glob("*.webp")}

# ---------------------------------------------------------------------------
# routing: Scout or the crew (tunable, observable, correctable)
# ---------------------------------------------------------------------------
ROUTE_WORDS = int(os.environ.get("NODATACENTERSJUSTFRIENDS_ROUTE_WORDS", "60"))
DEEP = [w.strip() for w in os.environ.get(
    "NODATACENTERSJUSTFRIENDS_ROUTE_KEYWORDS",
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
            # NODATACENTERSJUSTFRIENDS_SCOUT_BITS: 4 (default, packed 4-bit, ~1 GB for 1.7B) or 8
            # (int8 weights + int8 kernel, ~2 GB). 11-24: the same 1.7B asked far worse
            # questions here than in Ollama's Q4_K_M; 8 tests whether our 4-bit is the cause.
            bits = int(os.environ.get("NODATACENTERSJUSTFRIENDS_SCOUT_BITS", "4"))
            with GPU_LOCK:
                blocks = dequantized_blocks(self.path, 0, cfg.layers, dtype=dtype, device=device,
                                            q4mac=(device == "mps" and bits == 4), bits=8,
                                            int8=(bits == 8))   # true int8 storage (11-24)
                runner = BlockRunner(cfg, blocks, 0, device=device, dtype=dtype, max_sessions=6)
            stage = LocalStage(runner, (0, cfg.layers), name="light")
            # no float32 head copy for Scout (+1.2 GB; 11-25 the watchdog stopped the host)
            self.coord = Coordinator(self.path, HostPipeline([stage], cfg), device=device,
                                     dtype=torch.float32, head_f32=False)
            self.state = "ready"
            print(json.dumps({"event": "light_ready", "model": self.name}), flush=True)
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.state, self.error = "error", str(exc)[:200]
            print(json.dumps({"event": "light_error", "error": self.error}), flush=True)

    def run(self, messages, max_tokens, emit) -> None:
        ids = messages_ids(self.coord.tokenizer, messages)
        self.coord.generate_ids(ids, max_tokens=max_tokens, temperature=0.0,
                                on_token=lambda _t, text: emit(text))


REPLY_PREFIX = "\n<<reply starts>>"


def messages_ids(tokenizer, messages: list) -> list[int]:
    msgs = [{"role": m["role"], "content": str(m["content"])[:8000]}
            for m in messages[-HISTORY:] if m.get("role") in ("user", "assistant")]
    # one leading "about this project" note (project memory, 11-21) is kept
    if messages and messages[0].get("role") == "system":
        msgs = [{"role": "system", "content": str(messages[0]["content"])[:2000]}] + msgs
    # thinking stays off for chats (fast); a prompt ending in /think turns it on (11-23:
    # Scout's interview + crew planning reason first; without it the 1.7B asked for facts the
    # request already gave)
    think = bool(msgs) and str(msgs[-1]["content"]).rstrip().endswith("/think")
    # Scout's reply can start with given words (11-23 completion test): the text after
    # REPLY_PREFIX in the last user message becomes the start of the assistant's turn
    prefix = ""
    if msgs and REPLY_PREFIX in str(msgs[-1]["content"]):
        body, prefix = str(msgs[-1]["content"]).split(REPLY_PREFIX, 1)
        msgs = msgs[:-1] + [{"role": msgs[-1]["role"], "content": body.rstrip()}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=think) + prefix
    return tokenizer.encode(text, add_special_tokens=False)


def fit_context(tokenizer, messages: list, max_tokens: int, ctx: int | None = None):
    """Prompt + answer must fit the room devices keep for one conversation
    (fleet.CREW_CTX). Drop the oldest turns first (keeping a leading project note
    and the newest message), then cut the prompt from the front, then shorten
    the answer. 11-21: a follow-up after a long meal plan overran a device's
    1,024 tokens and the answer came back as "!!!!"."""
    from .fleet import CREW_CTX
    ctx = ctx or CREW_CTX
    keep_answer = max(128, min(max_tokens, ctx // 3))
    msgs = list(messages)
    ids = messages_ids(tokenizer, msgs)
    while len(ids) + keep_answer > ctx and len([m for m in msgs if m.get("role") != "system"]) > 1:
        i = 1 if msgs and msgs[0].get("role") == "system" else 0
        msgs.pop(i)
        ids = messages_ids(tokenizer, msgs)
    if len(ids) + keep_answer > ctx:
        ids = ids[-(ctx - keep_answer):]
    return ids, max(1, min(max_tokens, ctx - len(ids) - 8))


# ---------------------------------------------------------------------------
# wiring into the host
# ---------------------------------------------------------------------------
def heavy_name(state) -> str:
    return Path(state.model_path).name


def attach(state, light_path: str | None = None) -> None:
    """Give a HostState its job board (and Scout's model, if configured)."""
    if getattr(state, "jobs", None) is not None:
        return
    light_path = light_path or os.environ.get("NODATACENTERSJUSTFRIENDS_LIGHT", "")
    state.light = LightModel(light_path) if light_path else None

    def heavy_ok():
        if state.coordinator is None:
            why = state.fleet.status if state.fleet is not None else "no devices connected yet"
            return False, "the crew isn't ready: " + why, heavy_name(state)
        return True, "", heavy_name(state)

    def light_ok():
        lm = state.light
        if getattr(state, "scout_pool", None) is not None:      # Scout's pool of devices
            return True, "", (lm.name if lm else "Scout") + " · pool of devices"
        if lm is None:
            return False, "Scout's own model is off on this host (start it with --light)", ""
        if lm.state != "ready":
            return False, f"Scout's model is {lm.state}" + (f": {lm.error}" if lm.error else ""), lm.name
        return True, "", lm.name

    def heavy_run(messages, max_tokens, emit):
        state.pipeline.check_alive(timeout=5.0)
        ids, max_tokens = fit_context(state.coordinator.tokenizer, messages, max_tokens)
        state.coordinator.generate_ids(ids, max_tokens=max_tokens, temperature=0.0,
                                       on_token=lambda _t, text: emit(text))

    state.scout_pool_lock = threading.Lock()

    def light_run(messages, max_tokens, emit):
        """Scout's pool when it is up (one answer at a time through it), else the
        host Mac's Scout. A pool device dropping (or going quiet for 30 s) hands the
        answer to the Mac's Scout, which starts it over if words were already out
        (11-21: a phone dropped 9 words in and the answer failed)."""
        pool = getattr(state, "scout_pool", None)
        if pool is not None:
            said = []

            def out(text):
                said.append(text)
                emit(text)
            try:
                with state.scout_pool_lock:
                    pool.pipeline.check_alive(timeout=5.0)
                    ids = messages_ids(pool.tokenizer, messages)
                    pool.generate_ids(ids, max_tokens=max_tokens, temperature=0.0,
                                      on_token=lambda _t, text: out(text))
                return
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                if state.light is None or state.light.state != "ready":
                    raise
                if said:
                    if not hasattr(emit, "restart"):
                        raise
                    emit.restart()
                print(json.dumps({"event": "scout_pool_fallback", "words_out": len(said),
                                  "error": str(exc)[:160]}), flush=True)
        state.light.run(messages, max_tokens, emit)

    state.jobs = JobBoard(
        runners={"light": light_run, "heavy": heavy_run},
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
                            work=getattr(p, "forwards_ok", 0) if p else 0,
                            progress=getattr(p, "load_progress", None) if p else None))
    elif state.pipeline is not None:
        for st in state.pipeline.stages:
            if st.name in ("mac", "light"):
                continue
            out.append({"name": st.name, "layers": list(st.layers), "state": "serving",
                        "dev": state.dev.get(st.name, ""), "work": getattr(st, "forwards_ok", 0)})
    return out


RECENT_S = 30 * 60      # a device that contributed this recently keeps access while it reconnects


def eligibility(state, dev: str, client: str) -> tuple[bool, str]:
    """Can this caller use the crew? Contribution = in the pool and carrying layers
    (or already answered real work), or on standby after its check. A device that
    was contributing in the last 30 minutes keeps access while it is away (11-21:
    an iPhone locked its screen, dropped for a moment and lost the crew)."""
    ok, why = _eligibility(state, dev, client)
    recent = getattr(state, "recent_contrib", None)
    if recent is None:
        recent = state.recent_contrib = {}
    if ok and dev and why.startswith("contributing"):
        recent[dev] = time.time()
    elif not ok and dev and time.time() - recent.get(dev, 0) < RECENT_S:
        return True, "contributed in the last 30 minutes (reconnecting)"
    return ok, why


def _eligibility(state, dev: str, client: str) -> tuple[bool, str]:
    if os.environ.get("NODATACENTERSJUSTFRIENDS_OPEN_CREW") == "1":
        return True, "open crew (development setting)"
    if client in ("127.0.0.1", "::1", "localhost") and os.environ.get("NODATACENTERSJUSTFRIENDS_LOCAL_IS_HOST", "1") == "1":
        return True, "this is the host"
    if not dev:
        return False, "join the crew to use the shared network"
    for p in _peers(state):
        if p["dev"] and p["dev"] == dev:
            if p["work"] > 0:
                return True, f"contributing ({p['work']} pieces of verified work)"
            # 11-21: carrying layers counts. Waiting for "verified work" could wait
            # forever in a quiet camp, and the device's own first crew job runs
            # through its layers anyway.
            if p.get("state") == "serving" and p.get("layers"):
                return True, "contributing (carrying layers {}–{})".format(*p["layers"])
            # 11-21: checked and ready, but the planner has no layers for it right now
            # (one fast Mac can beat a phone over the internet). It volunteered and
            # will be used as soon as the crew needs it: that counts.
            if p.get("state") == "standby" and p.get("ms_per_layer"):
                return True, "contributing (on standby, ready when the crew needs it)"
            return False, "you've joined; finishing setup (the crew opens once your layers are in)"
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
        region = [{"name": os.environ.get("NODATACENTERSJUSTFRIENDS_REGION", "Home"),
                   "spot": os.environ.get("NODATACENTERSJUSTFRIENDS_REGION_SPOT", ""),
                   "online": len(online), "available": len(contributing), "active": active,
                   "you": True}]
    regions = [dict(r, online=_mask(r["online"]), available=_mask(r["available"]),
                    active=_mask(r["active"])) for r in region]
    gear = [{"name": d.get("name"), "kind": d.get("kind"), "layers": d.get("layers"),
             "state": d.get("state"), "ms_per_layer": d.get("ms_per_layer"),
             "work": d.get("work", 0), "this": bool(dev and d.get("dev") == dev),
             "model": d.get("model"), "memory_mb": d.get("memory_mb"), "pool": d.get("pool")} for d in peers]
    return {
        "demo": demo, "at": time.time(),
        "status": state.fleet.status if state.fleet is not None else "",
        "counts": {"online": len(online), "contributing": len(contributing), "active": active},
        "regions": regions, "gear": gear,
        "host_layers": (state.fleet.summary().get("mac_layers") if state.fleet is not None
                        else None),
        "crew": dict({"available": ok_h, "why": why_h, "model": name_h, "preview": True}, **_crew_loading(state, peers, ok_h)),
        "scout": {"available": ok_l, "why": why_l, "model": name_l,
                  "state": lm.state if lm else "off",
                  "where": ("pool" if getattr(state, "scout_pool", None) is not None else "host" if ok_l else "off"),
                  "pool": getattr(state, "scout_pool_info", None) if getattr(state, "scout_pool", None) is not None else None},
        "me": {"eligible": eligible, "why": why_e,
               # the host machine itself: it coordinates, it does not join as a device
               "host": (not demo and client in ("127.0.0.1", "::1", "localhost")
                        and os.environ.get("NODATACENTERSJUSTFRIENDS_LOCAL_IS_HOST", "1") == "1")},
        "jobs": jobs,
        "since": {"opened": state.jobs.opened, "crew_jobs": state.jobs.done["heavy"]["jobs"],
                  "crew_words": state.jobs.done["heavy"]["tokens"],
                  "scout_jobs": state.jobs.done["light"]["jobs"]},
        "route": {"min_words": ROUTE_WORDS, "keywords": DEEP},
        # pages that lost the host poll this (it is open to the invite, /status is
        # not): same code -> redial, new code -> reload
        "code": _code_version(),
    }


_CODE = []


def _code_version() -> str:
    """The page + engine hash (fixed for the life of the process: computed once)."""
    if not _CODE:
        try:
            from .host import code_version
            _CODE.append(code_version())
        except Exception:  # noqa: BLE001
            return ""
    return _CODE[0]


def _crew_loading(state, peers, ready) -> dict:
    """How far the crew is from ready, for the app's Home card (11-21): each
    loading device's share of its layer download, and a time estimate from how
    fast the bytes have been moving."""
    if ready:
        return {}
    now, rows = time.time(), []
    for p in peers:
        pr = p.get("progress") or {}
        if not pr.get("total") or now - pr.get("t", 0) > 30:      # stale: not loading now
            continue
        got, total = pr["got"], pr["total"]
        rate = (got - pr.get("got0", got)) / max(1e-3, pr.get("t", now) - pr.get("t0", now))
        eta = int((total - got) / rate) if rate > 1e4 else None
        rows.append({"name": p.get("name"), "pct": round(100 * got / total), "eta_s": eta,
                     "mb": round(got / 1e6), "of_mb": round(total / 1e6)})
    if not rows:
        return {"loading": None}
    etas = [r["eta_s"] for r in rows if r["eta_s"] is not None]
    return {"loading": {"devices": rows, "pct": round(sum(r["pct"] for r in rows) / len(rows)),
                        "eta_s": max(etas) if etas else None}}


def _json(handler, status: int, obj) -> None:
    handler._send(status, json.dumps(obj).encode(), "application/json")


def _client(handler) -> str:
    """'127.0.0.1' only for this Mac itself; through a tunnel or a proxy header it
    is the remote address (so the internet never counts as the host)."""
    from . import public
    if public.is_local(handler):
        return "127.0.0.1"
    ip = public.client_ip(handler)
    return "remote:" + ip if ip in ("127.0.0.1", "::1", "localhost") else ip


def handle_get(handler, state, route_path: str) -> bool:
    from urllib.parse import parse_qs, urlparse

    if route_path in ("/", "/worker", "/probe"):    # the app (+ the device check page)
        from . import public
        from .friends_ui import APP_PAGE, PROBE_PAGE
        body = (PROBE_PAGE if route_path == "/probe" else APP_PAGE).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Frame-Options", "DENY")
        handler.send_header("Referrer-Policy", "no-referrer")      # the invite never leaks in a Referer
        if public.PUBLIC and not public.is_local(handler):
            handler.send_header("Set-Cookie", public.cookie_header(state))
        handler.end_headers()
        handler.wfile.write(body)
        return True
    if route_path in ("/scout/local/info", "/scout/tokenizer.json", "/scout/tokenizer.js", "/shard/head"):
        return _scout_local_get(handler, state, route_path)
    if route_path == "/friends/status":
        q = parse_qs(urlparse(handler.path).query)
        _json(handler, 200, friends_status(state, (q.get("dev") or [""])[0][:40], _client(handler)))
        return True
    if route_path == "/static/marked.js":
        # markdown library for answers (marked v18, MIT); open without the invite like the page code
        body = (FOX_DIR.parent / "marked.js").read_bytes()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/javascript; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "public, max-age=86400")
        handler.end_headers()
        handler.wfile.write(body)
        return True
    if route_path == "/favicon.ico" or route_path.startswith("/static/fox/") and route_path.endswith(".png"):
        # site icon + link-preview card (PNG: every share preview reads it), open without the invite
        name = "icon-32.png" if route_path == "/favicon.ico" else route_path.rsplit("/", 1)[-1]
        if name not in SHARE_PNGS:
            _json(handler, 404, {"error": "no such image"})
            return True
        body = (FOX_DIR / name).read_bytes()
        handler.send_response(200)
        handler.send_header("Content-Type", "image/png")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "public, max-age=86400")
        handler.end_headers()
        handler.wfile.write(body)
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


def _scout_local_get(handler, state, route_path: str) -> bool:
    """Files a device needs to run Scout by itself (mesh/scout_local.py)."""
    from urllib.parse import parse_qs, urlparse

    from . import scout_local as sl
    lm = getattr(state, "light", None)
    path = getattr(lm, "path", None)
    if route_path == "/scout/local/info":
        kind = (parse_qs(urlparse(handler.path).query).get("kind") or [""])[0]
        _json(handler, 200, sl.info(state, "phone" if kind == "phone" else "computer"))
        return True
    if route_path == "/scout/tokenizer.js":
        body = (sl.STATIC / "scout_tok.js").read_bytes()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/javascript; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        return True
    if not path:
        _json(handler, 404, {"error": "Scout's small model isn't available right now"})
        return True
    if route_path == "/scout/tokenizer.json":
        body = sl.tokenizer_bytes(path)
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "public, max-age=86400")
        handler.end_headers()
        handler.wfile.write(body)
        return True
    q = parse_qs(urlparse(handler.path).query)
    if (q.get("model") or [""])[0] != Path(path).name:
        _json(handler, 404, {"error": "no such model here"})
        return True
    manifest, blob = sl.head_shard(path)
    if q.get("meta"):
        _json(handler, 200, manifest)
        return True
    handler.send_response(200)
    handler.send_header("Content-Type", "application/octet-stream")
    handler.send_header("Content-Length", str(len(blob)))
    handler.end_headers()
    from . import public
    public.send_capped(handler, memoryview(blob))
    return True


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


def _body(handler) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    if not 0 < length <= 200_000:
        raise ValueError("bad request size")
    body = json.loads(handler.rfile.read(length))
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    return body


def handle_post(handler, state, route_path: str) -> bool:
    if route_path in ("/device/identify", "/probe/report"):
        from .devices import clean_label, confirm, identify
        try:
            body = _body(handler)
            if route_path == "/device/identify":
                out = identify(body)
            else:                            # a person says what this device is
                if str(body.get("token", "")) != str(getattr(state, "token", "")):
                    raise ValueError("saving needs your invite code (open the probe from the join link)")
                sig = body.get("sig") or {}
                model = clean_label(body.get("model", ""))
                if not model:
                    raise ValueError("say which device this is")
                sig["gpu_score"] = body.get("gpu_score", sig.get("gpu_score"))
                sig["mem"] = body.get("mem")
                row = confirm(sig, model)
                print(json.dumps({"event": "device_confirmed", "model": model, "key": row["key"]}), flush=True)
                out = {"saved": True, "key": row["key"], "now": identify(sig)}
        except (ValueError, json.JSONDecodeError, OSError) as exc:
            _json(handler, 400, {"error": str(exc)})
            return True
        _json(handler, 200, out)
        return True
    if route_path in ("/scout/plan", "/scout/clarify"):
        try:
            body = _body(handler)
            if route_path == "/scout/plan":
                out = plan_for(state, str(body.get("text", ""))[:8000],
                               str(handler.headers.get("X-NDC-Device", ""))[:40], _client(handler),
                               joining=handler.headers.get("X-NDC-Joining") == "1")
            else:
                qa = [x for x in (body.get("qa") or []) if isinstance(x, dict)][:MAX_QUESTIONS]
                out = clarify(state, str(body.get("goal", ""))[:4000], qa, str(body.get("note", ""))[:1600],
                              bool(body.get("stop")))
        except (ValueError, json.JSONDecodeError) as exc:
            _json(handler, 400, {"error": str(exc)})
            return True
        _json(handler, 200, out)
        return True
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
            elif mode == "heavy" and body.get("split"):   # a built brief: parts run at once (11-23)
                job = state.jobs.submit_split(messages, **kw)
            else:                            # explicit mode: development/tests only
                job = state.jobs.submit(mode, messages, **kw)
        except RuntimeError as exc:
            _json(handler, 503, {"error": str(exc)})
            return True
        except (ValueError, json.JSONDecodeError) as exc:
            _json(handler, 400, {"error": str(exc)})
            return True
        from . import public
        public.note_job(public.client_ip(handler), job.id)          # per-address job cap
        _json(handler, 200, state.jobs.get(job.id))
        return True
    if route_path.startswith("/jobs/") and route_path.endswith("/revise"):     # 11-25 Deep Brief change
        try:
            dev = str(handler.headers.get("X-NDC-Device", ""))[:40]
            ok, why = eligibility(state, dev, _client(handler))
            if not ok:
                raise RuntimeError(why)
            body = _body(handler)
            job = state.jobs.submit_revise(route_path.split("/")[2], str(body.get("change", "")))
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
# the prompt-builder: Scout asks a few clarifying questions before a crew job
# ---------------------------------------------------------------------------
# The crew is friends' devices pooled together, so crew jobs wait in line. A sharp
# prompt gets one good answer instead of several retries; Scout spends the wait
# up front helping the user say what they want. Questions come from Scout's model
# when it is loaded and gives a usable question; otherwise from this bank (so the
# builder always works, and a small model can never derail it).
MAX_QUESTIONS = 3
# 11-23 live tests: the 1.7B judged "what is missing" badly (asked facts already given, or
# DONE to everything). Off until Butch picks who writes the questions; the brief goes straight on.
ASK_QUESTIONS = False   # 11-25 Deep Brief (Butch): no questions first; Scout plans the crew's questions instead
KINDS = [  # (kind, trigger words)
    ("plan", "plan,itinerary,trip,party,event,schedule,wedding,vacation,picnic,menu,budget,routine,workout"),
    ("code", "code,debug,script,program,app,function,bug,error,python,javascript,sql,api,website"),
    ("write", "write,essay,email,letter,report,post,story,speech,cover letter,caption,blog,article,poem,outline"),
    ("compare", "compare,research,analyze,analyse,versus,vs,which is better,pros and cons,review,strategy"),
]
BANK = {   # kind -> [(label for the brief, question, choices)]
    "plan": [("Who", "Who is this for, and how many people?", ["Just me", "Family", "A group of friends"]),
             ("When", "When is it, and how long should it run?", ["This weekend", "One day", "A full week"]),
             ("Limits", "Any budget or must-haves I should pass on?", ["Keep it cheap", "No limits", "Kid-friendly"])],
    "code": [("Tools", "What language or tools are you using?", ["Python", "JavaScript", "Not sure"]),
             ("Problem", "What should it do, or what's going wrong right now?", []),
             ("Answer", "Do you want just the code, or an explanation too?", ["Just the code", "Code + explanation", "Walk me through it"])],
    "write": [("Reader", "Who's going to read it?", ["A customer", "My boss", "Friends", "The public"]),
              ("Tone", "What tone should it have?", ["Friendly", "Professional", "Funny"]),
              ("Length", "How long should it be?", ["A short paragraph", "About one page", "Long and detailed"])],
    "compare": [("Use", "What will you use this for? What decision is it helping with?", []),
                ("Focus", "Anything to focus on or rule out?", ["Price", "Quality", "Ease of use"]),
                ("Depth", "How deep should the crew go?", ["Quick summary", "Pros and cons table", "Deep dive"])],
    "other": [("Goal", "What will you do with the answer? What's the end goal?", []),
              ("Details", "Any details the crew should know (who, where, limits)?", []),
              ("Shape", "What shape should the answer take?", ["A short list", "Step by step", "A detailed write-up"])],
}
CLARIFY_PROMPT = (
    "You are Scout. A person wants a stronger AI (the crew) to help with the request below. "
    "Your job is to understand what they really need before the crew starts. Read the request "
    "and the answers so far. If ONE missing detail would clearly change the crew's answer, ask "
    "it. Never ask about anything the request or the answers already say. Never ask for things "
    "the crew can sensibly assume. If you already understand enough, reply DONE.\n\n"
    "Request: {goal}\n{known}\n\n"
    "Reply with exactly one of:\nDONE\nor\nQUESTION: <one short question ending with ?>\n"
    "CHOICES: <short option> | <short option> | <short option>\n/no_think")


def kind_of(goal: str) -> str:
    low = goal.lower()
    for kind, words in KINDS:
        for w in words.split(","):
            if re.search(r"\b" + re.escape(w) + r"\b", low):
                return kind
    return "other"


def parse_question(text: str) -> tuple[str, list[str]] | None:
    """QUESTION/CHOICES lines from Scout's model, or None when unusable."""
    q = re.search(r"QUESTION:\s*(.+)", text)
    if not q:
        return None
    question = q.group(1).strip().strip('"').split("CHOICES:")[0].strip()
    if not (8 <= len(question) <= 160 and question.endswith("?")):
        return None
    choices = []
    c = re.search(r"CHOICES:\s*(.+)", text)
    if c:
        choices = [x.strip(' ."<>') for x in c.group(1).split("|")]
        choices = [x for x in choices if 0 < len(x) <= 40][:4]
    return question, choices


def build_brief(goal: str, qa: list[dict], note: str = "") -> str:
    lines = [goal.strip()]
    got = [x for x in qa if str(x.get("a", "")).strip() and x.get("a") != "skip"]
    if got:
        lines += ["", "Details from my chat with Scout:"]
        lines += [f"- {x.get('label') or x.get('q')}: {str(x['a']).strip()}" for x in got]
    if note.strip():
        lines += ["", note.strip()[:1600] if note.strip().startswith("About this project") else "About this project: " + note.strip()[:1600]]
    return "\n".join(lines)


ASK_PREFIX = "Before I start, I just need to know"
ASK_PREFIX_MORE = "Thanks! One more thing I need to know"
_STOP_WORDS = set("a an the my me i you your for to of and or in on with is are be it this that do does "
                  "help write plan make about looking want need some any before start just know thanks one more thing "
                  "would like should".split())


class _Enough(Exception):
    """Scout finished its sentence: stop generating."""


def _content_words(t: str) -> set:
    return {w for w in re.findall(r"[a-z0-9$]+", t.lower()) if w not in _STOP_WORDS and len(w) > 2}


_ABBREV = {"e.g", "i.e", "etc", "vs", "approx", "min", "max", "no", "mr", "mrs", "dr", "st"}


def _sentence_end(t: str) -> int:
    """Index just past the first real sentence end ('. ' + a new sentence, or a line break after
    text that doesn't introduce a list), ignoring e.g. / etc.; -1 if none yet."""
    for m in re.finditer(r"([.!])(\s+)(?=\S)|\n", t):
        if m.group(0) == "\n" or (m.group(2) and "\n" in m.group(2)):
            before = t[:m.start()].rstrip()
            if before and not before.endswith((":", "-", "—")) and len(before) > 12:
                return m.start() + (1 if m.group(1) else 0)
            continue
        word = re.search(r"([A-Za-z.]+)$", t[:m.start()])
        if word and word.group(1).lower().rstrip(".") in _ABBREV:
            continue
        return m.start() + 1
    return -1


def _choices_from(q: str) -> list[str]:
    """'Are you a beginner, intermediate, or advanced runner?' -> Beginner / Intermediate /
    Advanced runner. The last ' or ' splits off the final option; commas give the middle ones;
    the first option takes as many trailing words as the next option has."""
    q = q.strip().rstrip("?").strip()
    if " or " not in q:
        return []
    head, last = q.rsplit(" or ", 1)
    items = [x.strip() for x in head.rstrip(", ").split(",")]
    if len(items) > 1:
        middle = [x for x in items[1:] if x]
        k = max(1, len(middle[0].split())) if middle else 1
        opts = [" ".join(items[0].split()[-k:])] + middle + [last]
    else:
        k = max(1, len(last.split()) - 1)
        opts = [" ".join(head.split()[-k:]), last]
    opts = [o.strip(" ,.;:") for o in opts]
    if not 2 <= len(opts) <= 4 or any(not o or len(o) > 32 or len(o.split()) > 5 for o in opts):
        return []
    return [o[0].upper() + o[1:] for o in opts]


def clarify(state, goal: str, qa: list[dict], note: str = "", stop: bool = False) -> dict:
    """The next question for the brief, or done with the finished brief.
    11-24: Scout completes "Before I start, I just need to know..." (completion beats instructions
    for the 1.7B: 19 of 30 useful once it ran in int8). A question that mostly repeats the request
    is dropped; no question means the brief goes on. No fixed list."""
    asked = len(qa)
    done = {"done": True, "brief": build_brief(goal, qa, note)}
    if stop or asked >= MAX_QUESTIONS:
        return done
    lm = getattr(state, "light", None)
    if lm is None or lm.state != "ready" or getattr(state, "demo", False) or not ASK_QUESTIONS:
        return done
    msgs = [{"role": "user", "content": goal[:2000]}]
    for x in qa:
        msgs += [{"role": "assistant", "content": str(x.get("q", ""))},
                 {"role": "user", "content": str(x.get("a") or "skip")}]
    prefix = ASK_PREFIX if not qa else ASK_PREFIX_MORE
    msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + REPLY_PREFIX + prefix}
    out: list[str] = []

    def emit(t: str) -> None:
        out.append(t)
        text = "".join(out)
        # stop at the question mark or a real sentence end, never at "e.g." / "etc." or at a
        # line that only introduces a list ("your preferences:\n- Do you want...")
        body = text.lstrip(" :\n")
        if len(body.strip()) > 12 and ("?" in body or _sentence_end(body) > 0):
            raise _Enough()
    slot = state.jobs.slots["light"]
    if not slot.acquire(timeout=8):
        return done
    try:
        lm.run(msgs, 90, emit)
    except _Enough:
        pass
    except Exception:  # noqa: BLE001 - no question rather than a bad one
        return done
    finally:
        slot.release()
    tail = re.sub(r"[*#`]", "", re.sub(r"\s+", " ", "".join(out))).strip()
    tail = tail.lstrip(" :")
    if "?" in tail:
        tail = tail[:tail.index("?") + 1]                           # through the question mark
    elif _sentence_end(tail) > 0:
        tail = tail[:_sentence_end(tail)]
    tail = tail.strip()
    if len(tail) < 6 or re.search(r"<[^>]+>|\bDONE\b", tail):
        return done
    # "your preferences: - Do you want X?" -> the question after the colon
    m = re.search(r"[:\-–—]\s*-?\s*((?:do|does|are|is|would|will|what|which|how|who|when|where|should|can|could)\b.+)$",
                  tail, re.I)
    if m:
        tail = m.group(1)
    tail = tail.lstrip(" ,:-–—")
    if re.match(r"(?:do|does|are|is|would|will|what|which|how|who|when|where|should|can|could)\b", tail, re.I):
        question = tail[0].upper() + tail[1:]          # already a full question: show it alone
    else:
        question = prefix + " " + tail                # "...need to know your fitness level?"
    if not question.endswith("?"):
        question = question.rstrip(".!") + "?"
    # repeats the request back ("Are you looking for a road trip from X to Y?") -> no question
    qw, gw = _content_words(tail), _content_words(goal + " " + " ".join(str(x.get("a", "")) for x in qa))
    if qw and len(qw & gw) / len(qw) >= 0.7:
        return done
    # a choice the person already gave ("bread or cake?" after "how do I bake bread") -> answered
    said = " " + re.sub(r"[^a-z0-9$]+", " ", (goal + " " + " ".join(str(x.get("a", "")) for x in qa)).lower()) + " "
    for c in _choices_from(tail):
        cw = re.sub(r"[^a-z0-9$]+", " ", c.lower()).strip()
        if cw and f" {cw} " in said:
            return done
    for x in qa:                                      # a second question that re-asks the first
        pw = _content_words(str(x.get("q", "")))
        if pw and qw and len(qw & pw) / min(len(qw), len(pw)) >= 0.6:
            return done
    return {"done": False, "question": question[:220], "choices": _choices_from(tail), "label": "Detail",
            "kind": kind_of(goal), "n": asked + 1, "of": MAX_QUESTIONS, "source": "scout",
            "brief": build_brief(goal, qa, note)}


def plan_for(state, text: str, dev: str, client: str, joining: bool = False) -> dict:
    """What happens with this message: Scout answers, or build a brief for the crew.
    joining: the device is in its setup right now; the brief can be built while it
    finishes (the page holds it until the device is in)."""
    want, why = route(text)
    ok_l, why_l, name_l = state.jobs.available["light"]()
    ok_h, why_h, name_h = state.jobs.available["heavy"]()
    eligible, why_e = eligibility(state, dev, client)
    if want == "crew" and ok_h and (eligible or joining):
        return {"do": "build", "why": why, "crew_model": name_h, "joining": not eligible}
    if want == "crew":
        blocked = "not_eligible" if not eligible else "crew_down"
        return {"do": "scout" if ok_l else "none", "why": why, "blocked": blocked,
                "blocked_why": why_e if not eligible else why_h, "scout_why": why_l}
    if ok_l:
        return {"do": "scout", "why": why}
    if ok_h and eligible:
        return {"do": "build", "why": "Scout's model is off, so this goes to the crew"}
    return {"do": "none", "why": why_l if eligible else why_e}
