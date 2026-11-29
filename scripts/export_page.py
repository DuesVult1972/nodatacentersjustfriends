"""Write the site's page into meet/public/ for the Cloudflare Worker (Decision #184).

    python3 scripts/export_page.py            # then: cd meet && npx wrangler deploy (Butch's go)

What goes out: the page (index.html), the invite page, the device code (shader.js, the same
code devices run for the Python host), the page-host modules, the fox pictures. The code
version (a hash of all of it) goes into the page and into wrangler.toml's CODE_VERSION, so the
meeting point tells pages on older code to reload themselves. Model files are not exported:
the Worker passes those through to FILES_ORIGIN.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "meet" / "public"
STATIC = ROOT / "mesh" / "static"
MODULES = ["contribute_app.mjs", "contribute.mjs", "meetclient.mjs", "pagefleet.mjs", "pagehost.mjs",
           "planner.mjs", "scout_tok.js", "marked.js", "pageapp.mjs"]

# 11-27 (Butch: "port now"): the friends app (chats, projects, Scout, Deep Brief, gear, map), the same
# code the Python host serves, answered by the page host (mesh/static/pageapp.mjs)
APP_STUB = r"""<script>
window.NDC_WORKER = true;
(function () {
  var orig = window.fetch.bind(window), res, resHost;
  window.__ndcFetch = orig;
  window.NDC_READY = new Promise(function (r) { res = r; });
  window.NDC_PAGEHOST_P = new Promise(function (r) { resHost = r; });
  window.__ndcReadyResolve = function (api) { res(api); resHost(window.NDC_PAGEHOST); };
  try {   // the invite this browser came in with (the Worker's cookie is readable; the app wants it saved)
    var m = /(?:^|;\s*)ndc_token=([^;]+)/.exec(document.cookie);
    if (m && !localStorage.getItem('ndc_token')) localStorage.setItem('ndc_token', JSON.stringify(decodeURIComponent(m[1])));
  } catch (e) {}
  var ROUTES = /^\/(jobs(\/|$)|friends\/status|scout\/plan|scout\/local\/info|device\/identify|probe\/report)/;
  window.fetch = function (u, o) {
    try {
      var url = new URL(typeof u === 'string' ? u : u.url, location.href);
      if (url.origin === location.origin && ROUTES.test(url.pathname)) return window.NDC_READY.then(function (api) { return api.handle(url, o || {}); });
    } catch (e) {}
    return orig(u, o);
  };
})();
</script>"""
APP_START = r"""<script type="module">
import { startApp } from '/static/pageapp.mjs?v=%%CODE%%';
startApp({ code: '%%CODE%%' }).then((api) => window.__ndcReadyResolve(api))
  .catch((e) => { console.error(e); window.__ndcReadyResolve({ handle: async () => new Response(JSON.stringify({ error: 'the network did not start: ' + e.message }), { status: 503 }) }); });
</script>"""


def app_page(code: str) -> str:
    from mesh.friends_ui import APP_PAGE

    page = APP_PAGE
    old = "mod.startWorkerPage({ say, reload: selfReload, getLocalEngine })"
    assert old in page, "friends_ui changed: startWorkerPage call not found"
    page = page.replace(old, "(await window.NDC_PAGEHOST_P).startWorkerPage({ say, reload: selfReload, getLocalEngine })")
    i = page.index("<script>")
    page = page[:i] + APP_STUB + page[i:]
    page = page.replace("</body></html>", APP_START.replace("%%CODE%%", code) + "</body></html>")
    return page

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>No Data Centers, Just Friends</title>
<link rel="icon" href="/static/fox/icon-180.png">
<style>
  :root { --bg:#f6f8f7; --ink:#17201c; --muted:#5d6b64; --accent:#1f7a55; --card:#fff; --line:#dfe6e2; }
  @media (prefers-color-scheme: dark) { :root { --bg:#111614; --ink:#e7eeea; --muted:#9aa9a1; --accent:#4cc38a; --card:#1a201d; --line:#2a332e; } }
  * { box-sizing: border-box; }
  body { margin:0; font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--ink); }
  main { max-width:720px; margin:0 auto; padding:24px 16px 64px; }
  header { display:flex; gap:14px; align-items:center; margin-bottom:8px; }
  header img { width:56px; height:56px; border-radius:14px; }
  h1 { font-size:22px; margin:0; }
  .lead { color:var(--muted); margin:4px 0 20px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px; margin-bottom:16px; }
  #role { font-weight:600; margin:0 0 4px; }
  #status { color:var(--muted); font-size:14px; margin:0; min-height:1.5em; }
  button { font:inherit; border:0; border-radius:10px; padding:12px 18px; background:var(--accent); color:#fff; font-weight:600; cursor:pointer; }
  #contribute { width:100%; margin-top:12px; font-size:18px; }
  form { display:flex; gap:8px; }
  input[type=checkbox] { flex:none; width:auto; padding:0; margin:0 4px 0 0; }
  input { flex:1; font:inherit; padding:12px; border-radius:10px; border:1px solid var(--line); background:var(--bg); color:var(--ink); }
  .turn { border-top:1px solid var(--line); padding-top:10px; margin-top:10px; }
  .you { font-weight:600; margin:0 0 4px; }
  .crew { white-space:pre-wrap; margin:0; }
  .bad { color:#b3261e; }
  .small { color:var(--muted); font-size:14px; margin:8px 0 0; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:10px; }
  select { font:inherit; padding:6px 8px; border-radius:8px; border:1px solid var(--line); background:var(--bg); color:var(--ink); }
  a { color:var(--accent); }
  .spacer { flex:1; }
  details summary { cursor:pointer; color:var(--muted); font-size:14px; }
</style></head>
<body><main>
  <header><img src="/static/fox/icon-180.png" alt=""><div><h1>No Data Centers, Just Friends</h1></div></header>
  <p class="lead">An AI that runs on people's own devices instead of a data center. Ask it anything. Press Contribute to lend this device while the page is open: nothing to install, and closing the tab stops it.</p>
  <section class="card" aria-live="polite">
    <p id="role">Connecting…</p>
    <p id="status"></p>
    <button id="contribute" hidden>Contribute this device</button>
    <p id="mine" class="small" hidden></p>
    <div class="row small" hidden>
      <label for="model">Model</label><select id="model" aria-label="Which model to ask and help"></select>
      <label><input type="checkbox" id="needed" checked> help where needed</label>
    </div>
    <div class="row small">
      <label for="lend">Lend</label>
      <select id="lend" aria-label="How much of this device to lend">
        <option value="1">all it can give</option><option value="0.5">about half</option><option value="0.25">a quarter</option>
      </select>
      <span class="spacer"></span><a id="netlink" href="/network">See the network</a>
    </div>
    <details class="small"><summary>What other devices can see</summary>
      <p class="small"><b>Treat a public crew like a postcard.</b> The devices carrying layers get your question as numbers that a
      skilled person could turn back into words. Don't ask a public
      crew anything private: use a friends-only crew for that (below). Devices that link with yours also see your
      internet address, as in any peer-to-peer app: use a VPN if you want to hide it. The meeting point only sees who is connected and how much memory
      each device offers.</p>
      <p class="small" id="wordsnote"></p>
    </details>
    <details class="small" id="private"><summary>Friends-only crew</summary>
      <div id="pv-off">
        <p class="small">Make a crew of people you trust: only devices with the code help, and your questions only go
        to them. No stranger's device computes your conversations.</p>
        <div class="row"><button type="button" id="pv-new">Make a crew code</button></div>
        <form class="row" id="pv-join"><input id="pv-in" placeholder="or type a friend's crew code" aria-label="Crew code" autocomplete="off"><button>Join</button></form>
      </div>
      <div id="pv-on" hidden>
        <p class="small">You're in a friends-only crew. Code: <b id="pv-code"></b>. Send this link to friends you trust:</p>
        <input id="pv-link" readonly aria-label="Link for friends" onclick="this.select()">
        <div class="row"><button type="button" id="pv-leave">Leave and use the public crews</button></div>
      </div>
    </details>
  </section>
  <section class="card">
    <form id="ask"><input id="q" placeholder="Ask the crew…" autocomplete="off" aria-label="Your question"><button>Ask</button></form>
    <div id="log"></div>
  </section>
</main>
<script>window.NDC_WORKER = true;</script>
<script type="module">
  import { main } from '/static/contribute_app.mjs?v=%%CODE%%';
  main({ code: '%%CODE%%' }).catch((e) => { document.getElementById('role').textContent = 'Could not connect: ' + e.message; });
</script>
</body></html>
"""

INVITE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>No Data Centers, Just Friends</title>
<style>body{margin:0;font:16px/1.5 system-ui,sans-serif;display:grid;place-items:center;min-height:100vh;background:#f6f8f7;color:#17201c}
main{max-width:380px;padding:24px;text-align:center}img{width:120px;border-radius:24px}
input{font:inherit;padding:12px;border-radius:10px;border:1px solid #cfd8d3;width:100%;margin:12px 0}
button{font:inherit;font-weight:600;border:0;border-radius:10px;padding:12px 18px;background:#1f7a55;color:#fff;width:100%}</style></head>
<body><script>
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
</script><main><img src="/static/fox/hero.webp" alt=""><h1>You need an invite</h1>
<p>This is a small, invite-only test. Type the code a friend gave you.</p>
<form onsubmit="event.preventDefault(); location.href='/?token=' + encodeURIComponent(document.getElementById('c').value.trim())">
<input id="c" placeholder="invite code" autofocus autocomplete="off" autocapitalize="none" spellcheck="false" aria-label="Invite code"><button>Join</button></form></main>
<script>
// dashes go in by themselves (Butch 11-21; came back 11-29 after the move off the old host): after
// each finished code word, for a space, and before the number; capitals become small letters.
// No code word is the start of another, so a finished word is never ambiguous.
const W = new Set(%%WORDS%%), box = document.getElementById("c");
box.addEventListener("input", (e) => {
  if ((e.inputType || "").startsWith("delete") || box.selectionStart !== box.value.length) return;
  let v = box.value.toLowerCase().replace(/[\\s._]+/g, "-").replace(/-+/g, "-").replace(/([a-z])(\\d)/g, "$1-$2");
  const parts = v.split("-");
  if (parts.length <= 4 && W.has(parts[parts.length - 1])) v += "-";
  if (v !== box.value) box.value = v;
});
</script></body></html>
""".replace("%%WORDS%%", '["acorn", "amber", "anchor", "apple", "arrow", "aspen", "autumn", "badger", "bagel", "bamboo", "banjo", "barn", "basil", "beach", "beacon", "bean", "bear", "beaver", "berry", "birch", "biscuit", "bison", "blossom", "blue", "bluff", "boat", "bonfire", "boot", "brook", "bubble", "buckle", "bunny", "butter", "cabin", "cactus", "camel", "candle", "canoe", "canyon", "caramel", "cargo", "carrot", "castle", "cedar", "cello", "chalk", "cherry", "chess", "chili", "cider", "cinder", "citrus", "clay", "clover", "cloud", "cobalt", "cocoa", "comet", "compass", "coral", "cotton", "cougar", "cove", "coyote", "crane", "creek", "cricket", "crow", "cub", "cupcake", "daisy", "dawn", "delta", "denim", "desert", "dew", "dingo", "dolphin", "dove", "dragon", "drift", "drum", "dune", "eagle", "echo", "elk", "ember", "fable", "falcon", "fawn", "feather", "fern", "fiddle", "field", "fig", "finch", "firefly", "fjord", "flame", "flint", "fog", "forest", "fossil", "fox", "frost", "garden", "gecko", "geyser", "ginger", "glacier", "glade", "gnome", "goat", "gold", "goose", "granite", "grape", "grove", "gull", "harbor", "hazel", "heron", "hickory", "hill", "honey", "horizon", "husky", "iris", "island", "ivy", "jade", "jasper", "jelly", "juniper", "kayak", "kelp", "kettle", "kiwi", "koala", "lagoon", "lake", "lantern", "lark", "lava", "lemon", "lily", "lime", "linen", "llama", "lotus", "lynx", "maple", "marble", "marsh", "meadow", "melon", "mesa", "mint", "moose", "moss", "moth", "mountain", "mule", "nectar", "nest", "nutmeg", "oak", "oasis", "ocean", "olive", "onyx", "orbit", "orchid", "otter", "owl", "paddle", "panda", "pansy", "parrot", "peach", "pebble", "pecan", "pepper", "pine", "pinto", "plum", "pond", "poppy", "prairie", "puffin", "pumpkin", "quail", "quartz", "quill", "rabbit", "radish", "rain", "raven", "reed", "reef", "ridge", "river", "robin", "rocket", "rose", "ruby", "saddle", "sage", "salmon", "sandal", "sequoia", "shell", "sierra", "silver", "sketch", "sky", "slate", "sparrow", "spruce", "squash", "star", "stone", "storm", "sunset", "swan", "tide", "tiger", "timber", "toast", "topaz", "trail", "trout", "tulip", "tundra", "turtle", "valley", "velvet", "violet", "walnut", "walrus", "wave", "whale", "willow", "wind", "wolf", "wren", "yak", "yarrow", "zebra", "zinnia", "acre", "bloom", "gravel", "hammock", "igloo", "nugget"]')


NETWORK = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>The network · No Data Centers, Just Friends</title>
<link rel="icon" href="/static/fox/icon-180.png">
<style>
  :root { --bg:#f6f8f7; --ink:#17201c; --muted:#5d6b64; --accent:#1f7a55; --card:#fff; --line:#dfe6e2; --warn:#a15c00; }
  @media (prefers-color-scheme: dark) { :root { --bg:#111614; --ink:#e7eeea; --muted:#9aa9a1; --accent:#4cc38a; --card:#1a201d; --line:#2a332e; --warn:#e0a84f; } }
  * { box-sizing:border-box; }
  body { margin:0; font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--ink); }
  main { max-width:860px; margin:0 auto; padding:24px 16px 64px; }
  h1 { font-size:22px; margin:0 0 4px; }
  .lead { color:var(--muted); margin:0 0 18px; }
  .totals { display:flex; gap:12px; flex-wrap:wrap; margin-bottom:18px; }
  .tile { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px 16px; min-width:140px; }
  .tile b { display:block; font-size:26px; font-variant-numeric:tabular-nums; }
  .tile span { color:var(--muted); font-size:14px; }
  .crews { display:grid; grid-template-columns:repeat(auto-fill,minmax(240px,1fr)); gap:12px; }
  .crew { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px; }
  .crew h2 { font-size:17px; margin:0 0 2px; display:flex; justify-content:space-between; gap:8px; }
  .badge { font-size:13px; font-weight:600; color:var(--accent); }
  .badge.wait { color:var(--warn); }
  .bar { height:8px; border-radius:4px; background:var(--line); overflow:hidden; margin:10px 0 4px; }
  .bar i { display:block; height:100%; background:var(--accent); }
  .meta { color:var(--muted); font-size:14px; margin:0; font-variant-numeric:tabular-nums; }
  a { color:var(--accent); }
  #err { color:var(--warn); }
</style></head>
<body><main>
  <h1>The network</h1>
  <p class="lead">Every crew is one copy of the model, split across people's devices. Updates every few seconds. <a href="/">Back</a></p>
  <div class="totals">
    <div class="tile"><b id="t-crews">–</b><span>crews</span></div>
    <div class="tile"><b id="t-ready">–</b><span>answering now</span></div>
    <div class="tile"><b id="t-devs">–</b><span>devices lending</span></div>
    <div class="tile"><b id="t-visit">–</b><span>people asking</span></div>
    <div class="tile"><b id="t-words">–</b><span>words written, all time</span></div>
  </div>
  <p id="err" role="status"></p>
  <div class="crews" id="crews"></div>
</main>
<script>
const $ = (id) => document.getElementById(id);
const fmt = (n) => Number(n || 0).toLocaleString();
const plainPhase = (t) => /not enough memory|waiting for devices/.test(t) ? 'waiting for more devices to join' : /first and last layer|loading the model/.test(t) ? 'starting up'
  : /loading layers|planning/.test(t) ? 'loading the model onto devices' : /dropped/.test(t) ? 'a device left, reshuffling' : 'getting ready';
const gb = (mb) => (mb / 1000).toFixed(mb >= 10000 ? 0 : 1) + ' GB';
async function tick() {
  try {
    const r = await fetch('/crews' + location.search, { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status === 401 ? 'open this page from your invite link' : 'HTTP ' + r.status);
    const j = await r.json();
    const crews = j.crews || [];
    $('t-crews').textContent = fmt(crews.length);
    $('t-ready').textContent = fmt(crews.filter((c) => c.host && c.host.ready).length);
    $('t-devs').textContent = fmt(crews.reduce((a, c) => a + c.devices, 0));
    $('t-visit').textContent = fmt(crews.reduce((a, c) => a + c.visitors, 0));
    $('t-words').textContent = fmt(j.network_words);
    const box = $('crews');
    box.replaceChildren(...crews.map((c) => {
      const el = document.createElement('div');
      el.className = 'crew';
      const ready = c.host && c.host.ready;
      const pct = Math.min(100, Math.round(100 * c.mem_mb / Math.max(1, c.need_mb)));
      el.innerHTML = '<h2><span></span><span class="badge"></span></h2><div class="bar"><i></i></div><p class="meta m1"></p><p class="meta m2"></p>';
      el.querySelector('h2 span').textContent = 'Crew ' + c.crew;
      const b = el.querySelector('.badge');
      b.textContent = ready ? 'answering' : c.host ? 'loading' : 'forming';
      if (!ready) b.classList.add('wait');
      el.querySelector('.bar i').style.width = pct + '%';
      el.querySelector('.m1').textContent = gb(c.mem_mb) + ' of ' + gb(c.need_mb) + ' the model needs (' + pct + '%)';
      el.querySelector('.m2').textContent = c.devices + ' device' + (c.devices === 1 ? '' : 's') + ' · ' + c.visitors + ' asking · '
        + (c.host ? c.host.inFlight + ' answering now · ' : '') + fmt(c.words_served) + ' words written recently'
        + (!ready && c.host && c.host.phase ? ' · ' + plainPhase(c.host.phase) : '');
      return el;
    }));
    if (!crews.length) box.textContent = 'No crews right now. Open the site and press Contribute to start one.';
    $('err').textContent = '';
  } catch (e) { $('err').textContent = 'Could not load the network: ' + e.message; }
}
tick();
setInterval(tick, 5000);
</script></body></html>
"""

def shader_js(code: str) -> str:
    from mesh.webbk import ENGINE_JS, SHADER

    return "window.SHADER_SRC = " + json.dumps(SHADER) + ";\n" + f"const CODE_VERSION = {json.dumps(code)};\n" + ENGINE_JS


def main() -> None:
    from mesh.webbk import ENGINE_JS, SHADER

    from mesh.friends_ui import APP_PAGE
    h = hashlib.sha1((SHADER + ENGINE_JS + PAGE + INVITE + NETWORK + APP_PAGE).encode())
    for m in MODULES:
        h.update((STATIC / m).read_bytes())
    code = h.hexdigest()[:12]
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "static").mkdir(parents=True)
    (OUT / "index.html").write_text(app_page(code))              # the friends app (11-27)
    (OUT / "lite.html").write_text(PAGE.replace("%%CODE%%", code))  # the bare page (tests, fallback)
    (OUT / "invite.html").write_text(INVITE)
    (OUT / "network.html").write_text(NETWORK)
    from mesh.about_page import about_page          # 11-28: the README for visitors, at /about
    (OUT / "about.html").write_text(about_page())
    (OUT / "shader.js").write_text(shader_js(code))
    for m in MODULES:
        shutil.copy(STATIC / m, OUT / "static" / m)
    shutil.copytree(STATIC / "fox", OUT / "static" / "fox")
    shutil.copytree(STATIC / "install", OUT / "install")    # 11-27: the model downloader for Windows (no Python)
    # 11-27 (backup): the small files a new host needs, served by Cloudflare itself, so the
    # site keeps working when the old host (Butch's Mac) is down; the old host stays a fallback
    hf = STATIC / "hostfiles"
    if hf.exists():
        (OUT / "host" / "edges").mkdir(parents=True)
        (OUT / "scout").mkdir(parents=True)
        shutil.copy(hf / "model.json", OUT / "host" / "model")
        shutil.copy(hf / "tokenizer.json", OUT / "host" / "tokenizer.json")
        shutil.copy(hf / "edges_meta.json", OUT / "host" / "edges" / "meta")
        shutil.copy(hf / "tokenizer.json", OUT / "scout" / "tokenizer.json")
        shutil.copy(hf / "scout_tokenizer.js", OUT / "scout" / "tokenizer.js")
    # 11-29: the compact kit for asking privately (scripts/make_kit.mjs): a visitor's first question
    # downloads ~340 MB from the site instead of the full 1.2 GB first/last step
    kf = ROOT / "kit_files"
    if kf.exists():
        shutil.copytree(kf, OUT / "kit")
    # 11-28: Scout itself (scripts/make_scout.py), the site's fallback copy: devices share it
    # with each other first
    sf = ROOT / "scout_files"
    if (sf / "info.json").exists():
        (OUT / "scout").mkdir(parents=True, exist_ok=True)
        for f in ("info.json", "head.json"):
            shutil.copy(sf / f, OUT / "scout" / f)
        shutil.copytree(sf / "layers", OUT / "scout" / "layers")
        shutil.copytree(sf / "parts", OUT / "scout" / "parts")
    # 11-26: recipes for building layers from Hugging Face's copy (mesh/hubrecipe.py)
    from mesh import hubrecipe
    for name in hubrecipe.HUB_REPOS:
        if (ROOT / "models" / name).exists():
            hubrecipe.write_recipes(ROOT / "models" / name, OUT / "hub")
    # 11-27 (old host retired): recipes saved in the repo, for models no longer kept locally
    saved = STATIC / "hub_saved"
    if saved.exists():
        for d in saved.iterdir():
            if d.is_dir() and not (OUT / "hub" / d.name).exists():
                shutil.copytree(d, OUT / "hub" / d.name)
    # per-layer manifests (size, checksum, layout) the old host used to compute on request
    if (STATIC / "shardmeta").exists():
        shutil.copytree(STATIC / "shardmeta", OUT / "shardmeta")
    toml = ROOT / "meet" / "wrangler.toml"
    t = toml.read_text()
    t = re.sub(r'^CODE_VERSION = "[^"]*"', f'CODE_VERSION = "{code}"', t, flags=re.M)
    toml.write_text(t)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(json.dumps({"code": code, "files": sum(1 for f in OUT.rglob("*") if f.is_file()), "mb": round(size / 1e6, 2)}))


if __name__ == "__main__":
    main()
