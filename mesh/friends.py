"""No Data Centers, Just Friends: the people-facing pages over QwenMesh (2026-11-20).

    /            home + chat: Light | Heavy, Heavy job cards, friends-online dashboard
    /worker      "Join the compute pool": onboarding steps read from the engine's real
                 status lines, download progress, keep-awake state, chat in the same tab
    /friends/status   live counts + models + jobs (what both pages poll)
    /jobs, /jobs/<id>, /jobs/<id>/cancel   the job board (mesh/jobs.py)

Light = a small model on the host Mac (`mesh host --light models/Qwen3-1.7B`).
Heavy = the pooled model this host is running, labelled Preview with its real
name. Nothing on these pages is invented: counts come from the fleet, statuses
from the job board, download numbers from the engine. A host started with
DEMO data (scripts/friends_demo.py) says DEMO on every page.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from .jobs import JobBoard

HISTORY = 12          # messages of context sent with each request


# ---------------------------------------------------------------------------
# Light: a small model on the host Mac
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
        except Exception as exc:  # noqa: BLE001 - shown on the page as "Light: error"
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
    """Give a HostState its job board (and Light model, if configured)."""
    if getattr(state, "jobs", None) is not None:
        return
    light_path = light_path or os.environ.get("QWENMESH_LIGHT", "")
    state.light = LightModel(light_path) if light_path else None

    def heavy_ok():
        if state.coordinator is None:
            why = state.fleet.status if state.fleet is not None else "no devices connected yet"
            return False, "Heavy isn't ready: " + why, heavy_name(state)
        return True, "", heavy_name(state)

    def light_ok():
        lm = state.light
        if lm is None:
            return False, "Light is off on this host (start it with --light)", ""
        if lm.state != "ready":
            return False, f"Light is {lm.state}" + (f": {lm.error}" if lm.error else ""), lm.name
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


def friends_status(state) -> dict:
    """online = connected devices; contributing = devices holding layers of the
    pooled model; active = contributing devices while a Heavy answer is running."""
    devices = []
    if state.fleet is not None:
        devices = state.fleet.summary().get("devices", [])
    elif state.pipeline is not None:
        devices = [{"name": st.name, "layers": list(st.layers), "state": "serving"}
                   for st in state.pipeline.stages if st.name not in ("mac", "light")]
    jobs = state.jobs.counts()
    heavy_busy = jobs["heavy"]["processing"] > 0
    online = [d for d in devices if d.get("state") in ("serving", "standby")]
    contributing = [d for d in devices if d.get("state") == "serving"]
    ok_h, why_h, name_h = state.jobs.available["heavy"]()
    ok_l, why_l, name_l = state.jobs.available["light"]()
    lm = getattr(state, "light", None)
    return {
        "demo": bool(getattr(state, "demo", False)),
        "at": time.time(),
        "status": state.fleet.status if state.fleet is not None else "",
        "counts": {"online": len(online), "contributing": len(contributing),
                   "active": len(contributing) if heavy_busy else 0},
        "devices": devices,
        "host_layers": (state.fleet.summary().get("mac_layers") if state.fleet is not None
                        else None),
        "heavy": {"available": ok_h, "why": why_h, "model": name_h, "preview": True},
        "light": {"available": ok_l, "why": why_l, "model": name_l,
                  "state": lm.state if lm else "off"},
        "jobs": jobs,
    }


def _json(handler, status: int, obj) -> None:
    handler._send(status, json.dumps(obj).encode(), "application/json")


def handle_get(handler, state, route: str) -> bool:
    if route == "/":
        handler._send(200, HOME_PAGE.encode(), "text/html; charset=utf-8")
        return True
    if route == "/worker":
        handler._send(200, WORKER_PAGE.encode(), "text/html; charset=utf-8")
        return True
    if route == "/friends/status":
        _json(handler, 200, friends_status(state))
        return True
    if route.startswith("/jobs/"):
        job = state.jobs.get(route.split("/")[2])
        _json(handler, 200 if job else 404, job or {"error": "no such job"})
        return True
    return False


def handle_post(handler, state, route: str) -> bool:
    if route == "/jobs":
        try:
            length = int(handler.headers.get("Content-Length", "0"))
            if not 0 < length <= 200_000:
                raise ValueError("bad request size")
            body = json.loads(handler.rfile.read(length))
            mode = body.get("mode", "light")
            messages = body.get("messages") or []
            if not isinstance(messages, list):
                raise ValueError("messages must be a list")
            job = state.jobs.submit(mode, messages,
                                    max_tokens=min(int(body.get("max_tokens", 400)), 1024),
                                    conversation_id=str(body.get("conversation_id", ""))[:40],
                                    context_version=int(body.get("context_version", 0)))
        except RuntimeError as exc:          # mode not available right now
            _json(handler, 503, {"error": str(exc)})
            return True
        except (ValueError, json.JSONDecodeError) as exc:
            _json(handler, 400, {"error": str(exc)})
            return True
        _json(handler, 200, state.jobs.get(job.id))
        return True
    if route.startswith("/jobs/") and route.endswith("/cancel"):
        ok = state.jobs.cancel(route.split("/")[2])
        _json(handler, 200, {"cancelled": ok})
        return True
    return False


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
CSS = r"""
:root, [data-theme="friends"] {
  --bg: #fff7e8; --surface: #ffffff; --surface2: #fff1d6; --ink: #2b2118; --muted: #7d6b57;
  --line: #f0dfc0; --accent: #f59e0b; --accent-ink: #2b2118; --accent2: #ef6f4c;
  --ok: #23885a; --bad: #c83c3c; --radius: 18px; --pill: 999px;
  --font: ui-rounded, "SF Pro Rounded", -apple-system, system-ui, sans-serif;
  --shadow: 0 6px 24px rgba(160, 110, 40, .12);
}
[data-theme="minimal"] {
  --bg: #ffffff; --surface: #ffffff; --surface2: #f5f5f5; --ink: #0a0a0a; --muted: #6b6b6b;
  --line: #e6e6e6; --accent: #0a0a0a; --accent-ink: #ffffff; --accent2: #0a0a0a;
  --ok: #1d7a4f; --bad: #b42318; --radius: 10px; --pill: 999px;
  --font: -apple-system, "Helvetica Neue", system-ui, sans-serif; --shadow: none;
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.5 var(--font); }
a { color: inherit; }
button { font: inherit; color: inherit; cursor: pointer; }
:focus-visible { outline: 3px solid var(--accent2); outline-offset: 2px; }
.wrap { max-width: 760px; margin: 0 auto; padding: 0 18px; }
header.top { position: sticky; top: 0; z-index: 5; background: var(--bg);
  border-bottom: 1px solid var(--line); }
header.top .wrap { display: flex; align-items: center; gap: 10px; height: 58px; }
.brand { font-weight: 800; letter-spacing: -.01em; font-size: 17px; white-space: nowrap; }
.brand small { display: block; font-weight: 500; font-size: 11px; color: var(--muted); margin-top: -3px; }
.spacer { flex: 1; }
.pill { border: 1px solid var(--line); background: var(--surface); border-radius: var(--pill);
  padding: 6px 12px; font-size: 13px; display: inline-flex; gap: 6px; align-items: center; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); display: inline-block; }
.dot.on { background: var(--ok); }
.demo { background: #ffe066; color: #2b2118; text-align: center; font-size: 13px;
  font-weight: 700; padding: 4px; letter-spacing: .04em; }
.hero { padding: 34px 0 8px; }
.hero h1 { font-size: 28px; line-height: 1.2; margin: 0 0 6px; letter-spacing: -.02em; }
.hero p { margin: 0; color: var(--muted); }
.hero .join { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.btn { border: 0; border-radius: var(--pill); padding: 10px 18px; font-weight: 700;
  background: var(--accent); color: var(--accent-ink); }
.btn.ghost { background: transparent; border: 1px solid var(--line); color: var(--ink); font-weight: 600; }
.btn:disabled { opacity: .45; cursor: default; }
#thread { padding: 18px 0 220px; display: flex; flex-direction: column; gap: 14px; }
.msg { max-width: 92%; }
.msg.user { align-self: flex-end; background: var(--surface2); border-radius: var(--radius);
  padding: 10px 14px; white-space: pre-wrap; }
.msg.bot { align-self: flex-start; }
.who { font-size: 12px; color: var(--muted); margin-bottom: 3px; display: flex; gap: 8px; align-items: center; }
.body { white-space: pre-wrap; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
  box-shadow: var(--shadow); padding: 14px 16px; }
.card .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.status { font-weight: 700; }
.status.ready { color: var(--ok); } .status.failed, .status.cancelled { color: var(--bad); }
.note { font-size: 13px; color: var(--muted); }
.swirl { width: 16px; height: 16px; border-radius: 50%; border: 3px solid var(--line);
  border-top-color: var(--accent); animation: spin 1s linear infinite; display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .swirl { animation: none; } * { transition: none !important; } }
footer.composer { position: fixed; left: 0; right: 0; bottom: 0; background: linear-gradient(transparent, var(--bg) 22%);
  padding: 22px 0 14px; }
.modes { display: flex; gap: 6px; margin-bottom: 8px; align-items: center; flex-wrap: wrap; }
.seg { display: inline-flex; border: 1px solid var(--line); border-radius: var(--pill); background: var(--surface); padding: 3px; }
.seg button { border: 0; background: transparent; border-radius: var(--pill); padding: 6px 16px; font-weight: 700; }
.seg button[aria-pressed="true"] { background: var(--accent); color: var(--accent-ink); }
.seg button:disabled { opacity: .4; cursor: not-allowed; }
.modehint { font-size: 13px; color: var(--muted); flex: 1; min-width: 200px; }
form.ask { display: flex; gap: 8px; background: var(--surface); border: 1px solid var(--line);
  border-radius: var(--radius); padding: 6px; box-shadow: var(--shadow); }
form.ask textarea { flex: 1; border: 0; background: transparent; resize: none; font: inherit; color: inherit;
  padding: 8px 10px; min-height: 44px; max-height: 160px; outline: none; }
#toast { position: fixed; left: 50%; transform: translateX(-50%); bottom: 150px; z-index: 20;
  background: var(--ink); color: var(--bg); border-radius: var(--pill); padding: 10px 18px;
  font-weight: 700; box-shadow: var(--shadow); display: none; }
dialog#dash { border: 1px solid var(--line); border-radius: var(--radius); background: var(--surface);
  color: var(--ink); width: min(560px, 94vw); padding: 0; }
dialog#dash::backdrop { background: rgba(0,0,0,.25); }
.dash-h { display: flex; align-items: center; padding: 14px 18px; border-bottom: 1px solid var(--line); }
.dash-b { padding: 14px 18px 18px; }
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
.stat { background: var(--surface2); border-radius: 12px; padding: 10px; }
.stat b { font-size: 24px; display: block; font-variant-numeric: tabular-nums; }
.stat span { font-size: 12px; color: var(--muted); }
.dev { display: flex; gap: 8px; padding: 7px 0; border-top: 1px solid var(--line); font-size: 14px; }
.dev .k { color: var(--muted); font-size: 12px; }
.steps { list-style: none; padding: 0; margin: 14px 0 0; display: flex; flex-direction: column; gap: 8px; }
.steps li { display: flex; gap: 10px; align-items: center; color: var(--muted); }
.steps li .ic { width: 22px; height: 22px; border-radius: 50%; border: 2px solid var(--line);
  display: inline-flex; align-items: center; justify-content: center; font-size: 12px; flex: none; }
.steps li.done { color: var(--ink); } .steps li.done .ic { background: var(--ok); border-color: var(--ok); color: #fff; }
.steps li.now { color: var(--ink); font-weight: 700; } .steps li.now .ic { border-color: var(--accent); }
.steps li.err { color: var(--bad); } .steps li.err .ic { border-color: var(--bad); }
.bar { height: 8px; background: var(--surface2); border-radius: 99px; overflow: hidden; margin-top: 6px; }
.bar i { display: block; height: 100%; background: var(--accent); width: 0; transition: width .3s; }
details.log pre { background: var(--surface2); border-radius: 10px; padding: 10px; font-size: 12px;
  white-space: pre-wrap; max-height: 260px; overflow: auto; }
a.btn { text-decoration: none; display: inline-block; }
.msg.bot .card { min-width: min(520px, 100%); }
body.has-msgs .hero { padding: 14px 0 0; }
body.has-msgs .hero h1, body.has-msgs .hero > p { display: none; }
body.has-msgs .hero .join { margin-top: 0; }
@media (max-width: 560px) {
  header.top .wrap { gap: 6px; }
  .brand { font-size: 15px; white-space: normal; line-height: 1.15; }
  .brand small { display: none; }
  .pill { padding: 5px 9px; font-size: 12px; white-space: nowrap; }
  .hero h1 { font-size: 23px; }
  .modehint { font-size: 12px; min-width: 0; flex-basis: 100%; display: -webkit-box;
    -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
  .stats { grid-template-columns: 1fr 1fr 1fr; } .stat b { font-size: 20px; }
}
html, body { overflow-x: hidden; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
"""

# Chat + dashboard + theme, shared by both pages. Model text is always set with
# textContent (never innerHTML).
CHAT_JS = r"""
const $ = (s) => document.querySelector(s);
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
};
// ---- theme -------------------------------------------------------------
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  const b = $('#theme'); if (b) b.textContent = t === 'friends' ? 'Minimal' : 'Friends';
}
applyTheme(store.get('ndc_theme', 'friends'));
window.toggleTheme = () => { const t = store.get('ndc_theme', 'friends') === 'friends' ? 'minimal' : 'friends';
  store.set('ndc_theme', t); applyTheme(t); };
// ---- live status -------------------------------------------------------
let ST = null;
const MODE_HINT = {
  light: 'Light on purpose. Most questions don’t need 235 billion parameters. Faster replies and more room for everyone.',
  heavy: 'Bring in the whole neighborhood. More horsepower. More waiting.',
};
async function refresh() {
  try { ST = await (await fetch('/friends/status', { cache: 'no-store' })).json(); }
  catch (e) { ST = null; }
  const c = ST ? ST.counts : null;
  const fo = $('#friends'); if (fo) fo.innerHTML = c
    ? `<span class="dot ${c.online ? 'on' : ''}"></span>${c.online} friend${c.online === 1 ? '' : 's'} online`
    : '<span class="dot"></span>host unreachable';
  if (ST && ST.demo) $('#demo').style.display = 'block';
  paintModes(); paintDash();
}
setInterval(refresh, 4000);
// ---- modes -------------------------------------------------------------
let MODE = store.get('ndc_mode', 'light');
window.setMode = (m) => { MODE = m; store.set('ndc_mode', m); paintModes(); };
function paintModes() {
  for (const m of ['light', 'heavy']) {
    const b = $('#m-' + m); if (!b) continue;
    b.setAttribute('aria-pressed', String(MODE === m));
    const av = ST && ST[m] && ST[m].available;
    b.title = av ? (ST[m].model + (m === 'heavy' ? ' (Preview)' : '')) : (ST && ST[m] ? ST[m].why : 'host unreachable');
  }
  const h = $('#modehint'); if (!h) return;
  const info = ST && ST[MODE];
  let txt = MODE_HINT[MODE];
  if (info && !info.available) txt = info.why;
  else if (info && MODE === 'heavy') txt += ` Preview: today Heavy is ${info.model} shared across friends’ devices. The 235B is the goal, not live yet.`;
  else if (info) txt += ` (${info.model})`;
  h.textContent = txt;
}
// ---- conversation ------------------------------------------------------
let CONV = store.get('ndc_conv', null);
if (!CONV) CONV = { id: Math.random().toString(36).slice(2, 10), version: 0, msgs: [] };
const save = () => store.set('ndc_conv', CONV);
const STATUS_TEXT = {
  queued: (j) => 'Queued' + (j.queue_position ? ` — #${j.queue_position} in line` : ''),
  processing: () => 'Your friends are on it…',
  ready: () => 'Ready', failed: () => 'Failed', cancelled: () => 'Cancelled',
};
function render() {
  const th = $('#thread'); th.innerHTML = '';
  document.body.classList.toggle('has-msgs', CONV.msgs.length > 0);
  for (const m of CONV.msgs) {
    const el = document.createElement('div');
    if (m.role === 'user') { el.className = 'msg user'; el.textContent = m.content; th.appendChild(el); continue; }
    el.className = 'msg bot'; el.id = 'j-' + (m.job || '');
    const who = document.createElement('div'); who.className = 'who';
    who.textContent = (m.mode === 'heavy' ? 'Heavy' : 'Light') + (m.model ? ' · ' + m.model : '') +
      (m.mode === 'heavy' ? ' · Preview' : '');
    el.appendChild(who);
    const body = document.createElement('div'); body.className = 'body';
    body.textContent = m.content || '';
    if (m.mode === 'heavy') {
      const card = document.createElement('div'); card.className = 'card';
      const row = document.createElement('div'); row.className = 'row';
      if (m.status === 'queued' || m.status === 'processing') { const s = document.createElement('span'); s.className = 'swirl'; row.appendChild(s); }
      const st = document.createElement('span'); st.className = 'status ' + (m.status || '');
      st.textContent = (STATUS_TEXT[m.status] || (() => m.status))(m); row.appendChild(st);
      if (m.status === 'queued' || m.status === 'processing') {
        const sp = document.createElement('span'); sp.className = 'spacer'; row.appendChild(sp);
        const x = document.createElement('button'); x.className = 'btn ghost'; x.textContent = 'Cancel';
        x.onclick = () => fetch('/jobs/' + m.job + '/cancel', { method: 'POST' }); row.appendChild(x);
      }
      card.appendChild(row);
      if (m.version < CONV.version - 1 && m.status !== 'ready') {
        const n = document.createElement('div'); n.className = 'note';
        n.textContent = 'Started before your later messages; it answers the earlier question.'; card.appendChild(n);
      }
      if (m.content) { body.style.marginTop = '10px'; card.appendChild(body); }
      if (m.error) { const e = document.createElement('div'); e.className = 'note'; e.textContent = m.error; card.appendChild(e); }
      el.appendChild(card);
    } else {
      if (!m.content && (m.status === 'queued' || m.status === 'processing')) {
        const s = document.createElement('span'); s.className = 'swirl'; el.appendChild(s);
      }
      el.appendChild(body);
      if (m.error) { const e = document.createElement('div'); e.className = 'note'; e.textContent = m.error; el.appendChild(e); }
    }
    th.appendChild(el);
  }
}
function toast(text, jobId) {
  const t = $('#toast'); t.textContent = text; t.style.display = 'block';
  t.onclick = () => { const el = document.getElementById('j-' + jobId); if (el) el.scrollIntoView({ behavior: 'smooth' }); t.style.display = 'none'; };
  clearTimeout(toast.h); toast.h = setTimeout(() => { t.style.display = 'none'; }, 6000);
}
async function poll(m) {
  for (;;) {
    let j;
    try { const r = await fetch('/jobs/' + m.job, { cache: 'no-store' }); if (r.status === 404) { m.status = 'failed'; m.error = 'The host restarted and lost this job.'; break; } j = await r.json(); }
    catch (e) { await new Promise((r) => setTimeout(r, 2000)); continue; }
    const was = m.status;
    Object.assign(m, { status: j.status, content: j.text, model: j.model || m.model, error: j.error, queue_position: j.queue_position });
    render(); if (m.mode === 'light') window.scrollTo(0, document.body.scrollHeight);
    if (['ready', 'failed', 'cancelled'].includes(j.status)) {
      if (m.mode === 'heavy' && j.status === 'ready' && was !== 'ready') toast('Your friends figured it out! Your Heavy answer is ready.', m.job);
      break;
    }
    await new Promise((r) => setTimeout(r, m.mode === 'light' ? 300 : 1000));
  }
  save(); render();
}
async function send(text) {
  CONV.version += 1;
  CONV.msgs.push({ role: 'user', content: text });
  const history = CONV.msgs.filter((m) => m.role === 'user' || (m.status === 'ready' && m.content))
    .map((m) => ({ role: m.role === 'user' ? 'user' : 'assistant', content: m.content }));
  const mode = MODE;
  const m = { role: 'bot', mode, status: 'queued', content: '', version: CONV.version };
  CONV.msgs.push(m); save(); render(); window.scrollTo(0, document.body.scrollHeight);
  try {
    const r = await fetch('/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, messages: history, conversation_id: CONV.id, context_version: CONV.version }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    m.job = j.id; m.model = j.model; m.status = j.status; save(); render(); poll(m);
  } catch (e) { m.status = 'failed'; m.error = e.message; save(); render(); }
}
window.newChat = () => { CONV = { id: Math.random().toString(36).slice(2, 10), version: 0, msgs: [] }; save(); render(); };
function wireComposer() {
  const f = $('#ask'), ta = $('#prompt');
  ta.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); f.requestSubmit(); } });
  ta.addEventListener('input', () => { ta.style.height = 'auto'; ta.style.height = Math.min(160, ta.scrollHeight) + 'px'; });
  f.addEventListener('submit', (ev) => { ev.preventDefault(); const t = ta.value.trim(); if (!t) return; ta.value = ''; ta.style.height = 'auto'; send(t); });
}
// ---- dashboard ---------------------------------------------------------
window.openDash = () => { $('#dash').showModal(); paintDash(); };
function paintDash() {
  const b = $('#dash-b'); if (!b || !$('#dash').open) return;
  if (!ST) { b.textContent = 'Host unreachable.'; return; }
  const c = ST.counts, ago = Math.max(0, Math.round(Date.now() / 1000 - ST.at));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
  b.innerHTML = (ST.demo ? '<div class="demo" style="border-radius:8px;margin-bottom:10px">DEMO DATA — illustrative, not live</div>' : '') +
    `<div class="stats"><div class="stat"><b>${c.online}</b><span>online · connected</span></div>` +
    `<div class="stat"><b>${c.contributing}</b><span>contributing · holding layers</span></div>` +
    `<div class="stat"><b>${c.active}</b><span>active · in a Heavy answer now</span></div></div>` +
    `<div class="note">Heavy: ${esc(ST.heavy.model)} (Preview) — ${ST.heavy.available ? 'ready' : esc(ST.heavy.why)}` +
    ` · queued ${ST.jobs.heavy.queued}, running ${ST.jobs.heavy.processing}<br>` +
    `Light: ${esc(ST.light.model || 'off')} — ${ST.light.available ? 'ready' : esc(ST.light.why)}` +
    (ST.status ? `<br>Pool: ${esc(ST.status)}` : '') + `<br>Updated ${ago}s ago</div>` +
    '<div style="margin-top:10px">' + (ST.devices.length ? ST.devices.map((d) =>
      `<div class="dev"><span class="dot ${d.state === 'serving' ? 'on' : ''}"></span><div><div>${esc(d.name)}</div>` +
      `<div class="k">${esc(d.state)}${d.layers ? ' · layers ' + d.layers.join('–') : ''}` +
      `${d.kind ? ' · ' + esc(d.kind) : ''}${d.ms_per_layer && d.ms_per_layer < 1e5 ? ' · ' + d.ms_per_layer + ' ms/layer' : ''}</div></div></div>`).join('')
      : '<div class="note">No devices connected yet.</div>') +
    (ST.host_layers ? `<div class="dev"><span class="dot on"></span><div><div>Host Mac</div><div class="k">layers: ${ST.host_layers}</div></div></div>` : '') +
    '</div>';
}
"""

HEADER = r"""
<div id="demo" class="demo" style="display:none">DEMO DATA — counts and devices on this page are illustrative, not live</div>
<header class="top"><div class="wrap">
  <div class="brand">No Data Centers, Just Friends<small>Big AI. Small devices. Together.</small></div>
  <div class="spacer"></div>
  <button class="pill" id="friends" onclick="openDash()" aria-haspopup="dialog"><span class="dot"></span>…</button>
  <button class="pill" id="theme" onclick="toggleTheme()" aria-label="Switch look">Minimal</button>
</div></header>
<dialog id="dash" aria-label="Friends and devices"><div class="dash-h"><b>Friends &amp; devices</b>
  <div class="spacer"></div><button class="btn ghost" onclick="document.getElementById('dash').close()">Close</button></div>
  <div class="dash-b" id="dash-b"></div></dialog>
<div id="toast" role="status" aria-live="polite"></div>
"""

COMPOSER = r"""
<footer class="composer"><div class="wrap">
  <div class="modes">
    <div class="seg" role="group" aria-label="Model mode">
      <button id="m-light" onclick="setMode('light')" aria-pressed="true">Light</button>
      <button id="m-heavy" onclick="setMode('heavy')" aria-pressed="false">Heavy</button>
    </div>
    <div class="modehint" id="modehint" aria-live="polite"></div>
  </div>
  <form class="ask" id="ask" autocomplete="off">
    <label class="sr" for="prompt">Message</label>
    <textarea id="prompt" rows="1" placeholder="Ask your friends anything" enterkeyhint="send"></textarea>
    <button class="btn" type="submit">Send</button>
  </form>
</div></footer>
"""

HOME_PAGE = (r"""<!doctype html>
<html lang="en" data-theme="friends"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>No Data Centers, Just Friends</title><style>""" + CSS + r"""</style></head>
<body>""" + HEADER + r"""
<main class="wrap">
  <section class="hero" id="hero">
    <h1>Hey, friend. What do we want to compute today?</h1>
    <p>Chat right away. Your device can join the pool whenever you like.</p>
    <div class="join"><a class="btn" id="joinlink" href="/worker">Share your computing power</a>
      <button class="btn ghost" onclick="newChat()">New chat</button></div>
  </section>
  <div id="thread" aria-live="polite"></div>
</main>""" + COMPOSER + r"""
<script>""" + CHAT_JS + r"""
document.getElementById('joinlink').href = '/worker' + location.search;
wireComposer(); render(); refresh().then(() => { if (location.hash === '#friends') openDash(); });
for (const m of CONV.msgs) if (m.job && (m.status === 'queued' || m.status === 'processing')) poll(m);
</script></body></html>""")

WORKER_PAGE = (r"""<!doctype html>
<html lang="en" data-theme="friends"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Join the compute pool — No Data Centers, Just Friends</title><style>""" + CSS + r"""</style></head>
<body>""" + HEADER + r"""
<main class="wrap">
  <section class="hero">
    <h1>Join the compute pool</h1>
    <p>This device runs a slice of the shared model while this tab stays open and on screen.
      Nothing you type here is uploaded except your own questions. Saved layers stay on this device.</p>
  </section>
  <div class="card" id="onboard">
    <div class="row"><b id="me">This device</b><a href="#" id="rename" class="note">rename</a>
      <span class="spacer"></span><span class="note" id="awake"></span></div>
    <div id="consent" style="display:none;margin-top:10px">
      <p class="note" style="margin:0 0 10px">Joining downloads a few hundred MB of model layers to this device and uses
        its GPU while this page is open. You can leave any time by closing the tab.</p>
      <button class="btn" id="joinbtn">Join the compute pool</button>
    </div>
    <ol class="steps" id="steps">
      <li data-k="connect"><span class="ic">1</span><span>Connect to the host</span></li>
      <li data-k="check"><span class="ic">2</span><span>Check what this device can do</span></li>
      <li data-k="assign"><span class="ic">3</span><span id="assign-t">Get a slice of the model</span></li>
      <li data-k="download"><span class="ic">4</span><span style="flex:1">Download &amp; check layers <span id="dl-t" class="note"></span>
        <div class="bar" id="dl-bar" style="display:none"><i id="dl-i"></i></div></span></li>
      <li data-k="ready"><span class="ic">5</span><span>Ready</span></li>
      <li data-k="work"><span class="ic">6</span><span id="work-t">Helping answer questions</span></li>
    </ol>
    <p class="note" id="nowline" aria-live="polite" style="margin:12px 0 0"></p>
    <div class="row" style="margin-top:10px">
      <button class="btn ghost" onclick="clearSaved()">Remove saved layers</button>
    </div>
    <details class="log" style="margin-top:10px"><summary class="note">Details</summary><pre id="log">idle</pre></details>
  </div>
  <div id="thread" aria-live="polite"></div>
</main>""" + COMPOSER + r"""
<script>""" + CHAT_JS + r"""
wireComposer(); render(); refresh();
for (const m of CONV.msgs) if (m.job && (m.status === 'queued' || m.status === 'processing')) poll(m);
</script>
<script type="module">
import { startWorkerPage, clearSavedSlices } from '/shader.js';
const $ = (s) => document.querySelector(s);
const ORDER = ['connect', 'check', 'assign', 'download', 'ready', 'work'];
const lines = [];
function step(k, cls) {   // mark k as now/err; everything before it done
  const i = ORDER.indexOf(k);
  for (const li of document.querySelectorAll('#steps li')) {
    const j = ORDER.indexOf(li.dataset.k);
    li.className = j < i ? 'done' : j === i ? (cls || 'now') : '';
  }
}
// The engine reports what it does in plain lines; each step below is keyed off
// a real line (mesh/webbk.py), never a timer.
function say(s, cls) {
  const plain = String(s).replace(/<[^>]+>/g, '');
  lines.push(plain); $('#log').textContent = lines.slice(-40).join('\n');
  let m;
  if (plain.startsWith('connecting as')) step('connect');
  else if (plain === 'connected to coordinator') step('check');
  else if (plain.startsWith('measuring this device')) step('check');
  else if ((m = plain.match(/^assigned "([^"]*)" — layers (\d+):(\d+)/))) {
    step('download'); $('#assign-t').textContent = `Got layers ${m[2]}–${m[3]} of the model`;
  }
  else if (plain.startsWith('checking saved layers')) step('download');
  else if ((m = plain.match(/^downloading (\d+)\/(\d+) MB/))) {
    step('download'); const got = +m[1], tot = +m[2];
    $('#dl-t').textContent = `${got} / ${tot} MB`; $('#dl-bar').style.display = 'block';
    $('#dl-i').style.width = (tot ? Math.min(100, 100 * got / tot) : 0) + '%';
  }
  else if (plain.startsWith('using saved layers')) { step('download'); $('#dl-t').textContent = 'already saved on this device'; }
  else if (/^layers \d+:\d+ ready on this device/.test(plain)) step('ready');
  else if (/^forward #\S+ done/.test(plain)) { step('work'); $('#work-t').textContent = 'Helping answer questions — working now'; }
  else if (plain.startsWith('no free seat')) { step('assign', 'now'); $('#assign-t').textContent = 'The pool is full right now; checking again shortly'; }
  else if (plain.startsWith('tab backgrounded')) { $('#work-t').textContent = 'Paused: this tab is in the background'; }
  else if (plain.startsWith('host gone') || plain.startsWith('lost touch')) step('connect', 'err');
  else if (plain.startsWith('GPU device lost') || plain.startsWith('worker stopped')) step('ready', 'err');
  if (plain.startsWith('screen kept on')) $('#awake').textContent = '☀ screen stays on';
  else if (plain.includes('keep this screen on') || plain.includes('could not keep the screen on')) $('#awake').textContent = 'screen may sleep';
  if (!plain.startsWith('<-') && !plain.startsWith('forward #')) $('#nowline').textContent = plain;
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
if (joined) go();
else { $('#consent').style.display = 'block'; $('#joinbtn').onclick = go; }
</script></body></html>""")
