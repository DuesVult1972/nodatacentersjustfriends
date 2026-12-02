// The phone's 4-bit pass in WebGL2 (12-01, measured live: an iPad without WebGPU spent 130-240 ms a
// word on this step on its processor) picks the same words as the JS pass, much faster, in a
// real browser with WebGPU turned off (like Safari before iOS 26), from the site's copy of the kit.
//   node scripts/q4gl_browser_test.mjs
import { spawn } from 'node:child_process';
import http from 'node:http';
import { readFileSync, existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ROOT = new URL('..', import.meta.url).pathname;
const MODEL = 'Qwen3-30B-A3B-2507-AWQ.q4';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const srv = http.createServer((req, res) => {
  const u = new URL(req.url, 'http://x');
  const send = (p, type) => { if (!existsSync(p)) { res.writeHead(404); return res.end(); } res.writeHead(200, { 'Content-Type': type }); res.end(readFileSync(p)); };
  if (u.pathname === '/static/pagehost.mjs') return send(ROOT + 'mesh/static/pagehost.mjs', 'text/javascript');
  if (u.pathname.startsWith('/kit/') || u.pathname.startsWith('/hub/')) return send(ROOT + 'meet/public' + decodeURIComponent(u.pathname), 'application/octet-stream');
  res.writeHead(200, { 'Content-Type': 'text/html' }); res.end('<!doctype html><title>q4gl</title>');
}).listen(0, '127.0.0.1');
await new Promise((r) => srv.on('listening', r));
const PORT = srv.address().port, DBG = 9450 + Math.floor(Math.random() * 40), dir = mkdtempSync(tmpdir() + '/q4gl-');
const ch = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--disable-features=WebGPU', `http://127.0.0.1:${PORT}/`], { stdio: 'ignore' });
let fails = 0;
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 600) } : m.result.result.value);
  await sleep(1500);
  const r = await ev(`(async () => {
    const ph = await import('/static/pagehost.mjs');
    const kit = await ph.sitePhoneKit('${MODEL}', {});
    const scorer = ph.makeQ4ScorerGL(kit.head);
    const H = kit.head.H;
    // the scores themselves, against the JS formula, on a few rows
    const x = new Float32Array(H); for (let i = 0; i < H; i++) x[i] = Math.sin(i * 0.61) * 1.7;
    const s = await scorer(x);
    const { q, scale } = kit.head, G = 64, groups = H / G;
    let worst = 0;
    for (const v of [0, 1, 777, 20000, 99999, kit.head.vocab - 1]) {
      let tot = 0; const qb = (v * H) >> 1, sb = v * groups;
      for (let g = 0; g < groups; g++) { let t = 0; const o = qb + ((g * G) >> 1), ni = g * G;
        for (let i = 0; i < G / 2; i++) { const b = q[o + i]; t += ((b & 15) - 8) * x[ni + 2 * i] + ((b >> 4) - 8) * x[ni + 2 * i + 1]; } tot += t * scale[sb + g]; }
      worst = Math.max(worst, Math.abs(tot - s[v]) / Math.max(1, Math.abs(tot)));
    }
    const cpu = ph.makePhoneEdges({ ...kit, lookups: false });
    const gl = ph.makePhoneEdges({ ...kit, lookups: false, scorer });
    { const h0 = new Float32Array(H).fill(0.5); await cpu.next(h0); await gl.next(h0); }
    const picks = []; let tc = 0, tg = 0;
    for (let k = 0; k < 8; k++) {
      const h = new Float32Array(H); for (let i = 0; i < H; i++) h[i] = Math.sin(i * (0.37 + k * 0.11)) * (2 + k);
      let t0 = performance.now(); const a = await cpu.next(h); tc += performance.now() - t0;
      t0 = performance.now(); const b = await gl.next(h); tg += performance.now() - t0;
      picks.push([a, b]);
    }
    return { worst_rel: worst, same: picks.every(([a, b]) => a === b), picks, cpu_ms: +(tc / 8).toFixed(1), gl_ms: +(tg / 8).toFixed(1), webgpu: !!navigator.gpu };
  })()`);
  console.log('     ', JSON.stringify(r));
  const ok1 = r && !r.error && r.worst_rel < 1e-4; if (!ok1) fails++;
  console.log(`${ok1 ? 'ok  ' : 'FAIL'} WebGL's 4-bit scores match the JS formula (worst ${r && r.worst_rel})`);
  const ok2 = r && r.same; if (!ok2) fails++;
  console.log(`${ok2 ? 'ok  ' : 'FAIL'} it picks the same words as the JS pass (8 of 8)`);
  const ok3 = r && r.gl_ms < r.cpu_ms / 3; if (!ok3) fails++;
  console.log(`${ok3 ? 'ok  ' : 'FAIL'} much faster with no WebGPU (${r && r.gl_ms} ms vs ${r && r.cpu_ms} ms a word here)`);
  ws.close();
} finally { ch.kill('SIGKILL'); srv.close(); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1500); }
console.log(fails ? `${fails} FAILED` : 'Q4 IN WEBGL: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 2000);
