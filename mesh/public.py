"""Going online (2026-11-21): the gate in front of the host when it is reachable
from the internet through a tunnel (NODATACENTERSJUSTFRIENDS_PUBLIC=1).

The danger this closes: a tunnel (cloudflared) connects to the host from this
Mac, so every internet request arrives from 127.0.0.1. Without this gate every
stranger would look like the host itself (crew access, no invite needed). Here a
request is LOCAL only if it came from this Mac AND carries no proxy headers.

For everyone else, in public mode:
  * the invite code is required (link ?token=, then an HttpOnly cookie, or the
    X-NDC-Token header); a bad code is answered with a plain "you need an invite
    link" page, and repeated bad codes lock that address out for a while
  * only the app's own routes are reachable; every developer/test page is 404
  * per-address rate limits, at most 3 crew/Scout jobs in line per address,
    at most 8 device connections per address and 200 overall
  * layer downloads share a speed cap (NODATACENTERSJUSTFRIENDS_UPLOAD_MBPS, default 12 Mbps),
    so a friend's first join does not swamp the uplink (measured 11-21: 23.7 Mbps
    up, and 2.8 s of lag when it is full)
"""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from http.cookies import SimpleCookie
from urllib.parse import parse_qs, urlparse

PUBLIC = os.environ.get("NODATACENTERSJUSTFRIENDS_PUBLIC") == "1"
COOKIE = "ndc_token"
UPLOAD_MBPS = float(os.environ.get("NODATACENTERSJUSTFRIENDS_UPLOAD_MBPS", "12"))

ALLOW_GET = {"/p", "/p/", "/host/records", "/host/model", "/host/edges", "/host/edges/meta", "/host/tokenizer.json", "/pagehost.mjs", "/", "/worker", "/probe", "/friends/status", "/shader.js", "/shard", "/shard/head",
             "/scout/local/info", "/scout/tokenizer.json", "/scout/tokenizer.js", "/ws", "/diag/report", "/favicon.ico", "/static/marked.js"}
ALLOW_GET_PREFIX = ("/static/fox/", "/jobs/", "/hub/", "/static/contribute", "/static/meetclient.mjs",
                    "/static/pagefleet.mjs", "/static/pagehost.mjs", "/static/planner.mjs", "/static/scout_tok.js")
ALLOW_POST = {"/jobs", "/scout/plan", "/device/identify", "/probe/report"}
ALLOW_POST_SUFFIX = ("/cancel",)          # /jobs/<id>/cancel
# the "need an invite" page shows the fox; the page's own code files are plain client code (no
# secrets, no compute) and load without the code, because some iPhones' Safari does not send the
# invite cookie on module imports ("Importing a module script failed", 11-22). Layers, /ws, jobs stay gated.
OPEN_WITHOUT_TOKEN = {"/static/fox/", "/hub/", "/static/contribute", "/static/meetclient.mjs", "/static/pagefleet.mjs",
                      "/static/pagehost.mjs", "/static/planner.mjs", "/static/scout_tok.js", "/shader.js", "/scout/tokenizer.js", "/favicon.ico", "/static/marked.js"}
LIMITS = {"post_jobs": (20, 60), "post": (60, 60), "get": (900, 60), "badtoken": (10, 600),
          "badtoken_all": (300, 600)}   # wrong codes from the whole internet, per 10 min
MAX_JOBS_PER_ADDR = 3
MAX_WS_PER_ADDR = 8
MAX_WS_TOTAL = 200

_lock = threading.Lock()
_hits: dict[tuple, list[float]] = {}
_blocked: dict[str, float] = {}
_ws: dict[str, int] = {}
_jobs: dict[str, list] = {}


def proxied(handler) -> bool:
    h = handler.headers
    return bool(h.get("CF-Connecting-IP") or h.get("X-Forwarded-For") or h.get("CF-Ray"))


def client_ip(handler) -> str:
    h = handler.headers
    ip = h.get("CF-Connecting-IP") or (h.get("X-Forwarded-For") or "").split(",")[0].strip()
    if ip:
        return ip[:64]
    try:
        return handler.client_address[0]
    except Exception:  # noqa: BLE001
        return ""


def is_local(handler) -> bool:
    """This Mac itself: loopback AND no proxy headers (a tunnel adds them)."""
    try:
        addr = handler.client_address[0]
    except Exception:  # noqa: BLE001
        return False
    return addr in ("127.0.0.1", "::1") and not proxied(handler)


def presented_token(handler) -> str:
    q = parse_qs(urlparse(handler.path).query)
    from .invite import normalize
    if q.get("token"):
        return normalize(q["token"][0])
    if handler.headers.get("X-NDC-Token"):
        return normalize(handler.headers["X-NDC-Token"])
    raw = handler.headers.get("Cookie")
    if raw:
        c = SimpleCookie()
        try:
            c.load(raw)
        except Exception:  # noqa: BLE001
            return ""
        if COOKIE in c:
            return c[COOKIE].value
    return ""


def _rate(key: tuple, limit: tuple[int, int]) -> bool:
    n, window = limit
    now = time.time()
    with _lock:
        hits = [t for t in _hits.get(key, []) if now - t < window]
        if len(hits) >= n:
            _hits[key] = hits
            return False
        hits.append(now)
        _hits[key] = hits
        return True


def _allowed_path(method: str, path: str) -> bool:
    if method == "GET":
        return path in ALLOW_GET or path.startswith(ALLOW_GET_PREFIX)
    return path in ALLOW_POST or (path.startswith("/jobs/") and path.endswith(ALLOW_POST_SUFFIX))


NEED_INVITE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" type="image/png" sizes="32x32" href="/static/fox/icon-32.png"><link rel="apple-touch-icon" href="/static/fox/icon-180.png"><meta property="og:type" content="website"><meta property="og:site_name" content="No Data Centers, Just Friends"><meta property="og:title" content="No Data Centers, Just Friends"><meta property="og:description" content="Crowd-computed AI, as capable as it’s cute. Old phones and computers, pooled with friends."><meta property="og:image" content="https://nodatacentersjustfriends.com/static/fox/share.png"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta name="twitter:card" content="summary_large_image"><meta name="description" content="Crowd-computed AI, as capable as it’s cute. Old phones and computers, pooled with friends."><title>No Data Centers, Just Friends</title>
<style>body{font:17px/1.5 -apple-system,system-ui,sans-serif;background:#dcf2e8;color:#202020;margin:0;
display:flex;min-height:100vh;align-items:center;justify-content:center;padding:20px}
.c{max-width:420px;width:100%;text-align:center}img{width:140px}h1{font-family:Rockwell,Georgia,serif;margin:.3em 0}
form{display:flex;flex-direction:column;gap:10px;margin:18px 0 8px}
input{font:inherit;font-size:18px;padding:12px 14px;border:3px solid #202020;border-radius:14px;background:#fff;text-align:center}
input:focus{outline:3px solid #63b9e7;outline-offset:2px}
button{font:inherit;font-weight:800;font-size:18px;padding:12px;border:3px solid #202020;border-radius:14px;
background:#f47a27;color:#202020;box-shadow:4px 4px 0 #202020;cursor:pointer}
.bad{color:#a12a1c;font-weight:700}.note{color:#5d5346;font-size:15px}</style></head>
<body><div class="c"><img src="/static/fox/surprised.webp" alt="Scout the fox">
<h1>Got an invite code?</h1><p>This runs on friends’ devices, so for now you need a friend’s invite.</p>
<form method="get" action="/"><label for="code" class="note">Your invite code</label>
<input id="code" name="token" placeholder="maple-otter-river-cloud-42" autocapitalize="none" autocomplete="off"
 autocorrect="off" spellcheck="false" enterkeyhint="go" required%%AUTOFOCUS%%>
<button type="submit">Join</button></form>%%WRONG%%
<p class="note">Or open the invite link your friend sent you.</p></div>
<script>
// 11-26: a browser that was invited before never gets stuck here (two devices sat on this
// screen after a test move lost the code): use the code this browser saved, once per tab
try {
  const saved = JSON.parse(localStorage.getItem("ndc_token") || '""');
  const q = new URLSearchParams(location.search);
  const go = () => location.replace(location.pathname.replace(/invite([.]html)?$/, "") + "?token=" + encodeURIComponent(saved) + location.hash);
  if (saved && !q.get("token") && !sessionStorage.getItem("ndc_autojoin")) {
    sessionStorage.setItem("ndc_autojoin", "1");
    go();
  } else if (saved) {
    // never a dead end for an invited browser: keep trying every 2 minutes (the host may
    // be down, or the code may come back); a stranger with no saved code is left alone
    setTimeout(go, 120000);
  }
} catch (e) {}

// dashes go in by themselves (Butch 11-21): after each finished code word, for a
// space, and before the number; capitals become small letters. No code word is
// the start of another, so a finished word is never ambiguous.
const W = new Set(%%WORDS%%), box = document.getElementById("code");
box.addEventListener("input", (e) => {
  if ((e.inputType || "").startsWith("delete") || box.selectionStart !== box.value.length) return;
  let v = box.value.toLowerCase().replace(/[\s._]+/g, "-").replace(/-+/g, "-").replace(/([a-z])(\d)/g, "$1-$2");
  const parts = v.split("-");
  if (parts.length <= 4 && W.has(parts[parts.length - 1])) v += "-";
  if (v !== box.value) box.value = v;
});
</script></body></html>"""


def gate(handler, state, method: str) -> bool:
    """True = carry on. False = this function already answered."""
    if not PUBLIC or is_local(handler):
        return True
    if _www_redirect(handler):
        return False
    path = urlparse(handler.path).path
    ip = client_ip(handler)
    now = time.time()
    with _lock:
        until = _blocked.get(ip, 0)
    if until > now:
        handler._send(429, b'{"error":"too many tries; wait a few minutes"}', "application/json")
        return False
    if not _allowed_path(method, path):
        handler._send(404, b'{"error":"not found"}', "application/json")
        return False
    if path.startswith(tuple(OPEN_WITHOUT_TOKEN)):
        return _rate((ip, "get"), LIMITS["get"]) or _too_many(handler)
    tok = presented_token(handler)
    good = bool(tok) and hmac.compare_digest(tok.encode(), str(state.token).encode())
    if not good:
        if tok and not _rate(("*", "badtoken"), LIMITS["badtoken_all"]):
            # a crowd of addresses guessing at once: refuse every wrong code for a while
            handler._send(429, b'{"error":"too many tries; wait a few minutes"}', "application/json")
            return False
        if tok and not _rate((ip, "badtoken"), LIMITS["badtoken"]):
            with _lock:
                _blocked[ip] = now + 600
            handler._send(429, b'{"error":"too many tries; wait a few minutes"}', "application/json")
            return False
        if method == "GET" and path in ("/", "/worker", "/probe"):
            wrong = '<p class="bad" role="alert">That code didn’t work. Check the spelling and try again.</p>' if tok else ""
            from .invite import WORDS
            body = (NEED_INVITE.replace("%%WRONG%%", wrong).replace("%%WORDS%%", json.dumps(WORDS))
                    .replace("%%AUTOFOCUS%%", " autofocus" if tok else "")).encode()
            handler.send_response(401)
            handler.send_header("Content-Type", "text/html; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
        else:
            handler._send(401, b'{"error":"you need an invite link"}', "application/json")
        return False
    bucket = ("post_jobs" if (method == "POST" and path == "/jobs") else
              "post" if method == "POST" else "get")
    if not _rate((ip, bucket), LIMITS[bucket]):
        return _too_many(handler)
    if method == "POST" and path == "/jobs" and active_jobs(state, ip) >= MAX_JOBS_PER_ADDR:
        handler._send(429, b'{"error":"you already have 3 questions in line; wait for one to finish"}',
                      "application/json")
        return False
    return True


def _www_redirect(handler) -> bool:
    """One address for everyone: www.<domain> answers with a permanent redirect
    to the bare domain (same path and ?token=), so the invite cookie lives on
    one address only."""
    host = (handler.headers.get("Host") or "").split(":")[0].lower()
    if not host.startswith("www.") or len(host) < 6:
        return False
    bare = host[4:]
    if not all(c.isalnum() or c in ".-" for c in bare):
        return False
    target = f"https://{bare}{handler.path if handler.path.startswith('/') else '/'}"
    handler.send_response(308)          # 308 keeps POST a POST
    handler.send_header("Location", target)
    handler.send_header("Content-Length", "0")
    handler.end_headers()
    return True


def _too_many(handler) -> bool:
    handler._send(429, b'{"error":"slow down a little"}', "application/json")
    return False


def cookie_header(state) -> str:
    """Set on the app page so every later request (fetch, module, WebSocket)
    carries the invite without exposing it to scripts."""
    return f"{COOKIE}={state.token}; Path=/; Max-Age=2592000; Secure; HttpOnly; SameSite=Strict"


# -- per-address bookkeeping -----------------------------------------------------
def note_job(ip: str, job_id: str) -> None:
    with _lock:
        _jobs.setdefault(ip, []).append(job_id)
        _jobs[ip] = _jobs[ip][-20:]


def active_jobs(state, ip: str) -> int:
    with _lock:
        ids = list(_jobs.get(ip, []))
    n = 0
    for jid in ids:
        j = state.jobs.get(jid) if getattr(state, "jobs", None) else None
        if j and j.get("status") in ("queued", "processing"):
            n += 1
    return n


def ws_open(handler) -> bool:
    if not PUBLIC or is_local(handler):
        return True
    ip = client_ip(handler)
    with _lock:
        if _ws.get(ip, 0) >= MAX_WS_PER_ADDR or sum(_ws.values()) >= MAX_WS_TOTAL:
            return False
        _ws[ip] = _ws.get(ip, 0) + 1
    return True


def ws_closed(handler) -> None:
    if not PUBLIC or is_local(handler):
        return
    ip = client_ip(handler)
    with _lock:
        _ws[ip] = max(0, _ws.get(ip, 0) - 1)


class UploadCap:
    """One shared speed limit for layer downloads that leave through the tunnel."""

    def __init__(self, mbps: float):
        self.rate = mbps * 1e6 / 8
        self.lock = threading.Lock()
        self.next_free = time.time()

    def wait(self, nbytes: int) -> None:
        if self.rate <= 0:
            return
        with self.lock:
            now = time.time()
            start = max(now, self.next_free)
            self.next_free = start + nbytes / self.rate
            delay = start - now
        if delay > 0:
            time.sleep(delay)


UPLOAD = UploadCap(UPLOAD_MBPS)


def send_capped(handler, view) -> None:
    """Write a big body in 256 KB pieces, paced by the upload cap when it leaves
    through the tunnel (home Wi-Fi devices fetch at full speed: they never touch
    the internet uplink)."""
    capped = PUBLIC and proxied(handler)
    step = 1 << 18
    for off in range(0, len(view), step):
        piece = view[off:off + step]
        if capped:
            UPLOAD.wait(len(piece))
        handler.wfile.write(piece)
