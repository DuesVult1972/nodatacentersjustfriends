// Graphics chip vs processor on the same layers of the live model (11-28: crew answers broke only
// when the Mac carried the LAST layers). Loads a 2-layer slice twice in a headless browser on
// this computer, runs the same input through both engines, compares. Memory only, no saving.
//   node scripts/slice_compare_live.mjs 46 48     (and 0 2 for comparison)
import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir, homedir } from 'node:os';
const [A, B] = process.argv.slice(2).map(Number);
const SITE = 'https://nodatacentersjustfriends.com';
const TOKEN = readFileSync(homedir() + '/.nodatacentersjustfriends/online/invite_token', 'utf8').trim().slice(0, 100);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DBG = 9640 + Math.floor(Math.random() * 50), dir = mkdtempSync(tmpdir() + '/slice-');
const ch = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `${SITE}/lite.html?token=${encodeURIComponent(TOKEN)}`], { stdio: 'ignore' });
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 600) } : m.result.result.value);
  await sleep(4000);
  const r = await ev(`(async () => {
    // keep the page from contributing: this is a test browser
    const m = await import('/shader.js');
    const url = '/shard?model=Qwen3-30B-A3B-2507-AWQ&start=${A}&end=${B}';
    const H = 2048, n = +(${JSON.stringify(process.argv[4] || "24")});
    let s = 12345; const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
    const X = new Float32Array(n * H);
    for (let i = 0; i < X.length; i++) { const u = rnd() || 1e-9, v = rnd(); X[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(6.2832 * v); }
    for (let r = 0; r < n; r++) { X[r * H + 4] = 600; X[r * H + 1500] = -400; }   // a couple of giants, like the real stream
    const t0 = performance.now();
    const G = await m.createEngine(url, { maxCtx: 64, onStatus: () => {} });
    const tg = performance.now();
    const g = G.forwardBatch ? await G.forwardBatch(X, n, 0) : null;
    const g1 = new Float32Array(n * H); for (let r = 0; r < n; r++) g1.set(await G.forward(X.subarray(r * H, (r + 1) * H), r), r * H);
    const C = await m.createCpuEngine(url, { maxCtx: 64, onStatus: () => {} });
    const c = new Float32Array(n * H); for (let r = 0; r < n; r++) c.set(await C.forward(X.subarray(r * H, (r + 1) * H), r), r * H);
    const cmp = (a, b) => { if (!a) return null; let num = 0, den = 0, mx = 0, bad = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; if (!Number.isFinite(a[i])) bad++; num += d * d; den += b[i] * b[i]; mx = Math.max(mx, Math.abs(d)); } return { rel: +(Math.sqrt(num / den)).toFixed(5), maxdiff: +mx.toFixed(3), nonfinite: bad }; };
    return { layers: '${A}-${B}', engine: G.kind || 'webgpu', batch_vs_cpu: cmp(g, c), rows_vs_cpu: cmp(g1, c), batch_vs_rows: cmp(g, g1), load_s: +((tg - t0) / 1000).toFixed(1), cpu_norm: +Math.sqrt(c.reduce((a, v) => a + v * v, 0)).toFixed(1) };
  })()`);
  console.log(JSON.stringify(r));
} finally { ch.kill('SIGKILL'); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1500); }
setTimeout(() => process.exit(0), 2000);
