// Scout in a real browser (11-28): the page downloads Scout from the site (pieces stitched by the
// Worker), checks it, runs it on the graphics chip and answers.
//   node scripts/scout_browser_test.mjs http://localhost:<port> <invite>
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const [SITE, INVITE] = process.argv.slice(2);
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DBG = 9800 + Math.floor(Math.random() * 90), dir = mkdtempSync(tmpdir() + '/scout-');
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `${SITE}/lite.html?token=${INVITE}`], { stdio: 'ignore' });
let fails = 0;
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 400) } : m.result.result.value);
  await sleep(3000);
  const r = await ev(`(async () => {
    const m = await import('/shader.js');
    const info = await (await fetch('/scout/local/info')).json();
    const said = []; const t0 = performance.now();
    const sc = await m.startLocalScout({ info, say: (x) => said.push(x) });
    const load = Math.round(performance.now() - t0);
    const ask = async (q, n) => { let t = ''; const t1 = performance.now(); await sc.generate([{ role: 'user', content: q }], n, (w) => { t += w; }); return { t, ms: Math.round(performance.now() - t1) }; };
    const a = await ask('What is the capital of France? Answer in one word.', 30);
    const b = await ask('Name three primary colors.', 60);
    return { load, a, b, msPerToken: sc.msPerToken, said: said.filter((x) => /checksum|saved|layers/.test(x)).slice(-3) };
  })()`);
  console.log(JSON.stringify(r).slice(0, 900));
  const clean = (s) => String(s || '').replace(/<think>[\s\S]*?(<\/think>|$)/g, '');
  const ok1 = r && r.a && /paris/i.test(clean(r.a.t)), ok2 = r && r.b && /red/i.test(clean(r.b.t)) && /blue/i.test(clean(r.b.t));
  console.log(`${ok1 ? 'ok  ' : 'FAIL'} Scout answers a fact (Paris)`); if (!ok1) fails++;
  console.log(`${ok2 ? 'ok  ' : 'FAIL'} Scout answers a list (red, blue)`); if (!ok2) fails++;
  ws.close();
} finally { chrome.kill('SIGKILL'); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1000); }
console.log(fails ? `${fails} FAILED` : 'SCOUT IN A REAL BROWSER: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 1200);
