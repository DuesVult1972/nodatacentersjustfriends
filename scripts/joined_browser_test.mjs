// Steps of different conversations run as one pass (11-30, Butch: real batching back, #179), in a
// real browser on the graphics chip: the joined pass gives the same numbers as one conversation
// at a time, keeps each conversation's memory apart, and really joins steps that wait together.
// Dense: the small test model (fixtures). Mixture of experts: one real layer of the crew's 30B,
// built from Hugging Face the way devices build it (MOE=1; ~330 MB download, small on memory).
//   node scripts/joined_browser_test.mjs          (MOE=1 for the 30B layer too)
import { spawn } from 'node:child_process';
import http from 'node:http';
import { readFileSync, existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ROOT = new URL('..', import.meta.url).pathname;
const FIX = ROOT + 'fixtures/qwen3-0.6b/';
const BIG = 'Qwen3-30B-A3B-2507-AWQ';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const page = `<!doctype html><script type=module>
import { createEngine } from '/shader.js';
// 4 conversations with different opening lengths; then 3 one-word steps each:
// A = one conversation at a time, B = all 4 steps sent at once (they join)
window.run = async (url, H) => {
  const rows = (seed, n) => { const X = new Float32Array(n * H); for (let i = 0; i < X.length; i++) X[i] = Math.sin(i * 0.013 + seed) * 0.8; return X; };
  const lens = [3, 7, 5, 11], S = ['c1', 'c2', 'c3', 'c4'], STEPS = 3;
  const E = await createEngine(url, { maxCtx: 64, maxSessions: 4, onStatus: () => {} });
  if (!E.stepJoined) return { error: 'no stepJoined on this engine' };
  const open = async () => { for (let i = 0; i < 4; i++) { E.reset(S[i]); E.useSession(S[i]); await E.forwardBatch(rows(i, lens[i]), lens[i], 0); } };
  await open();
  const A = [];
  for (let s = 0; s < STEPS; s++) for (let i = 0; i < 4; i++) {
    E.useSession(S[i]); A.push(await E.forward(rows(10 + i * 7 + s, 1), lens[i] + s));
  }
  await open();
  const B = new Array(A.length), before = { ...E.joinedSteps };
  for (let s = 0; s < STEPS; s++) {
    const outs = await Promise.all(S.map((id, i) => E.stepJoined(id, lens[i] + s, rows(10 + i * 7 + s, 1))));
    outs.forEach((o, i) => { B[s * 4 + i] = o; });
  }
  const passes = E.joinedSteps.passes - before.passes, joined = E.joinedSteps.joined - before.joined;
  let worstCos = 1, worstRel = 0;
  for (let k = 0; k < A.length; k++) {
    let d = 0, na = 0, nb = 0, e = 0;
    for (let i = 0; i < H; i++) { d += A[k][i] * B[k][i]; na += A[k][i] ** 2; nb += B[k][i] ** 2; e += (A[k][i] - B[k][i]) ** 2; }
    worstCos = Math.min(worstCos, d / Math.sqrt(na * nb)); worstRel = Math.max(worstRel, Math.sqrt(e / na));
  }
  // timing: 4 conversations' steps one by one vs joined (20 rounds each, after warm-up)
  const R = 20; let t0 = performance.now();
  for (let r = 0; r < R; r++) for (let i = 0; i < 4; i++) { E.useSession(S[i]); await E.forward(rows(r + i, 1), 20); }
  const sepMs = (performance.now() - t0) / R; t0 = performance.now();
  for (let r = 0; r < R; r++) await Promise.all(S.map((id, i) => E.stepJoined(id, 20, rows(r + i, 1))));
  const joinMs = (performance.now() - t0) / R;
  // a lone step still runs at once (no waiting for company)
  t0 = performance.now(); await E.stepJoined('c1', 21, rows(99, 1)); const loneMs = performance.now() - t0;
  return { steps: A.length, passes, joined, worstCos: +worstCos.toFixed(6), worstRel: +worstRel.toExponential(2),
           one_by_one_ms: +sepMs.toFixed(1), joined_ms: +joinMs.toFixed(1), lone_ms: +loneMs.toFixed(1) };
};
// 11-30: the load-time swap check. One slow reading (a busy moment) doesn't stop a load; a
// slowdown that repeats does. Slowness is made by delaying the GPU's "done" answers.
window.slowLoad = async (url, slowCalls) => {
  const Q = GPUQueue.prototype, B = GPUBuffer.prototype, wd = Q.onSubmittedWorkDone, ma = B.mapAsync;
  let armed = 0;
  const late = (f) => async function (...a) { const r = await f.apply(this, a); if (armed > 0) { armed--; await new Promise((ok) => setTimeout(ok, 60)); } return r; };
  Q.onSubmittedWorkDone = late(wd); B.mapAsync = late(ma);
  try {
    const said = [];
    const E = await createEngine(url, { maxCtx: 16, maxSessions: 1, onStatus: (t) => said.push(String(t)), onLayerStart: (l) => { if (l === 2) armed = slowCalls; } });
    return { loaded: true, layers: E.manifest.end - E.manifest.start, rechecked: said.some((t) => /one slow reading/.test(t)) };
  } catch (e) { return { loaded: false, error: String(e.message || e).slice(0, 160) }; }
  finally { Q.onSubmittedWorkDone = wd; B.mapAsync = ma; }
};
// 12-02: a batch of prompt words through one layer, experts read once per batch (grouped) vs once
// per word (old): same numbers, and the time a batch takes each way
window.batchCmp = async (url, H, n, R) => {
  const rows = (seed, k) => { const X = new Float32Array(k * H); for (let i = 0; i < X.length; i++) X[i] = Math.sin(i * 0.0071 + seed * 1.3) * 0.8; return X; };
  const res = {};
  for (const grouped of [false, true]) {
    globalThis.NDC_MOE_GROUPED = grouped;   // explicit both ways (off by default on devices)
    const E = await createEngine(url, { maxCtx: 256, maxSessions: 1, onStatus: () => {} });
    E.reset('s'); E.useSession('s');
    const out = await E.forwardBatch(rows(1, n), n, 0);
    E.reset('s'); E.useSession('s'); await E.forwardBatch(rows(2, n), n, 0);      // warm
    const t0 = performance.now();
    for (let r = 0; r < R; r++) { E.reset('s'); E.useSession('s'); await E.forwardBatch(rows(3 + r, n), n, 0); }
    res[grouped ? 'grouped' : 'old'] = { out, ms: (performance.now() - t0) / R };
    if (E.dispose) E.dispose();
  }
  globalThis.NDC_MOE_GROUPED = undefined;
  let worstCos = 1, worstRel = 0;
  for (let k = 0; k < n; k++) {
    let d = 0, na = 0, nb = 0, e = 0;
    for (let i = 0; i < H; i++) { const a = res.old.out[k * H + i], b = res.grouped.out[k * H + i]; d += a * b; na += a * a; nb += b * b; e += (a - b) ** 2; }
    worstCos = Math.min(worstCos, d / Math.sqrt(na * nb)); worstRel = Math.max(worstRel, Math.sqrt(e / na));
  }
  return { rows: n, worstCos: +worstCos.toFixed(6), worstRel: +worstRel.toExponential(2), old_ms: +res.old.ms.toFixed(1), grouped_ms: +res.grouped.ms.toFixed(1),
           old_ms_word: +(res.old.ms / n).toFixed(2), grouped_ms_word: +(res.grouped.ms / n).toFixed(2) };
};
window.profile = async (url) => { const E = await createEngine(url, { maxCtx: 64, maxSessions: 2, onStatus: () => {} }); const r = await E.profilePass(); if (E.dispose) E.dispose(); return r; };
window.ready = true;
</script>`;
const srv = http.createServer((req, res) => {
  const u = new URL(req.url, 'http://x');
  const send = (path, type = 'application/octet-stream') => {
    if (!existsSync(path)) { res.writeHead(404); return res.end('not here'); }
    res.writeHead(200, { 'Content-Type': type }); res.end(readFileSync(path));
  };
  if (u.pathname === '/shader.js') return send(ROOT + 'meet/public/shader.js', 'text/javascript');
  if (u.pathname.startsWith('/hub/')) return send(ROOT + 'meet/public' + decodeURIComponent(u.pathname));
  if (u.pathname === '/shard') {
    const a = u.searchParams.get('start');
    if (u.searchParams.get('model') === BIG) {                 // built from Hugging Face, like a device
      if (u.searchParams.get('meta')) return send(`${ROOT}meet/public/shardmeta/${BIG}/${a}.json`, 'application/json');
      res.writeHead(404); return res.end('no host copy');
    }
    return send(FIX + 'shard/' + a + (u.searchParams.get('meta') ? '.json' : '.bin'));
  }
  res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(page);
}).listen(0, '127.0.0.1');
await new Promise((r) => srv.on('listening', r));
const PORT = srv.address().port, DBG = 9800 + Math.floor(Math.random() * 90);
const dir = mkdtempSync(tmpdir() + '/joined-');
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `http://127.0.0.1:${PORT}/`], { stdio: 'ignore' });
let fails = 0;
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 400) } : m.result.result.value);
  for (let i = 0; i < 40 && !(await ev('!!window.ready')); i++) await sleep(250);
  const check = (label, r) => {
    const ok = r && !r.error && r.worstCos >= 0.9999 && r.worstRel <= 0.01 && r.joined === r.steps && r.passes <= r.steps / 4 + 1;
    if (!ok) fails++;
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}: ${JSON.stringify(r)}`);
  };
  const fix = JSON.parse(readFileSync(FIX + 'model', 'utf8'));
  check('dense test model, 2 layers: joined steps match one at a time', await ev(`run('/shard?start=0&end=2', ${fix.hidden})`));
  {
    const one = await ev(`slowLoad('/shard?start=0&end=4', 4)`);
    const ok1 = one && one.loaded && one.layers === 4 && one.rechecked; if (!ok1) fails++;
    console.log(`${ok1 ? 'ok  ' : 'FAIL'} one slow reading while loading doesn't stop the load: ${JSON.stringify(one)}`);
    const rep = await ev(`slowLoad('/shard?start=0&end=4', 40)`);
    const ok2 = rep && !rep.loaded && /partial:2:.*3 times/.test(rep.error); if (!ok2) fails++;
    console.log(`${ok2 ? 'ok  ' : 'FAIL'} a slowdown that repeats still stops it (GPU swapping): ${JSON.stringify(rep)}`);
  }
  if (process.env.BATCH) {
    // 12-02: prompt words in a batch read each expert once (grouped): same numbers, faster
    const big = JSON.parse(readFileSync(ROOT + 'mesh/static/hostfiles/model.json', 'utf8'));
    for (const n of (process.env.BATCH_ROWS || '8').split(',').map(Number)) {
      const r = await ev(`batchCmp('/shard?model=${BIG}&start=0&end=1', ${big.hidden}, ${n}, 10)`);
      const ok = r && !r.error && r.worstCos >= 0.9999 && r.worstRel <= 0.01;
      if (!ok) fails++;
      console.log(`${ok ? 'ok  ' : 'FAIL'} the crew's 30B, 1 real layer, ${n} prompt words at once: grouped experts give the same numbers: ${JSON.stringify(r)}`);
    }
  }
  if (process.env.BATCH) {
    const big = JSON.parse(readFileSync(ROOT + 'mesh/static/hostfiles/model.json', 'utf8'));
    const r = await ev(`profile('/shard?model=${BIG}&start=0&end=1')`);
    const ok = r && !r.error && r.realMs > 0 && r.emptyMs >= 0 && r.jobs > r.passes;
    if (!ok) fails++;
    console.log(`${ok ? 'ok  ' : 'FAIL'} where a word's time goes on this chip (1 real 30B layer): ${JSON.stringify(r)}`);
  }
  if (process.env.MOE) {
    const big = JSON.parse(readFileSync(ROOT + 'mesh/static/hostfiles/model.json', 'utf8'));
    check("the crew's 30B (experts), 1 real layer: joined steps match one at a time", await ev(`run('/shard?model=${BIG}&start=0&end=1', ${big.hidden})`));
  }
  ws.close();
} finally {
  chrome.kill('SIGKILL'); srv.close(); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1000);
}
console.log(fails ? `${fails} FAILED` : 'JOINED STEPS IN A REAL BROWSER: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 1200);
