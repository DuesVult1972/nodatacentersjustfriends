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
           "planner.mjs", "scout_tok.js", "marked.js"]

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
  input { flex:1; font:inherit; padding:12px; border-radius:10px; border:1px solid var(--line); background:var(--bg); color:var(--ink); }
  .turn { border-top:1px solid var(--line); padding-top:10px; margin-top:10px; }
  .you { font-weight:600; margin:0 0 4px; }
  .crew { white-space:pre-wrap; margin:0; }
  .bad { color:#b3261e; }
</style></head>
<body><main>
  <header><img src="/static/fox/icon-180.png" alt=""><div><h1>No Data Centers, Just Friends</h1></div></header>
  <p class="lead">An AI that runs on people's own devices instead of a data center. Ask it anything. Press Contribute to lend this device while the page is open: nothing to install, and closing the tab stops it.</p>
  <section class="card" aria-live="polite">
    <p id="role">Connecting…</p>
    <p id="status"></p>
    <button id="contribute" hidden>Contribute this device</button>
  </section>
  <section class="card">
    <form id="ask"><input id="q" placeholder="Ask the crew…" autocomplete="off" aria-label="Your question"><button>Ask</button></form>
    <div id="log"></div>
  </section>
</main>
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
<input id="c" placeholder="invite code" autofocus aria-label="Invite code"><button>Join</button></form></main></body></html>
"""


def shader_js(code: str) -> str:
    from mesh.webbk import ENGINE_JS, SHADER

    return "window.SHADER_SRC = " + json.dumps(SHADER) + ";\n" + f"const CODE_VERSION = {json.dumps(code)};\n" + ENGINE_JS


def main() -> None:
    from mesh.webbk import ENGINE_JS, SHADER

    h = hashlib.sha1((SHADER + ENGINE_JS + PAGE + INVITE).encode())
    for m in MODULES:
        h.update((STATIC / m).read_bytes())
    code = h.hexdigest()[:12]
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "static").mkdir(parents=True)
    (OUT / "index.html").write_text(PAGE.replace("%%CODE%%", code))
    (OUT / "invite.html").write_text(INVITE)
    (OUT / "shader.js").write_text(shader_js(code))
    for m in MODULES:
        shutil.copy(STATIC / m, OUT / "static" / m)
    shutil.copytree(STATIC / "fox", OUT / "static" / "fox")
    # 11-26: recipes for building layers from Hugging Face's copy (mesh/hubrecipe.py)
    from mesh import hubrecipe
    for name in hubrecipe.HUB_REPOS:
        if (ROOT / "models" / name).exists():
            hubrecipe.write_recipes(ROOT / "models" / name, OUT / "hub")
    toml = ROOT / "meet" / "wrangler.toml"
    t = toml.read_text()
    t = re.sub(r'^CODE_VERSION = "[^"]*"', f'CODE_VERSION = "{code}"', t, flags=re.M)
    toml.write_text(t)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(json.dumps({"code": code, "files": sum(1 for f in OUT.rglob("*") if f.is_file()), "mb": round(size / 1e6, 2)}))


if __name__ == "__main__":
    main()
