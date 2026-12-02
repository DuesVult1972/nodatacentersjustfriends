// 12-02 (Butch: "this better be a universal fix not custom for my device"): the phone's 4-bit
// output-layer pass on the graphics chip, old shader vs the wide one, in headless Chrome on
// whatever chip this machine has. Real size (151,936 words x 2,048) and a small model's size,
// random 4-bit codes. Same finalists as the processor pass (the exact pass after decides the word),
// scores within float rounding, and the time a word for each.
//   node scripts/q4_shader_test.mjs
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ROOT = new URL('..', import.meta.url).pathname;
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const WEB = 9700 + Math.floor(Math.random() * 200), PORT = WEB + 300;
const web = spawn('python3', ['-m', 'http.server', String(WEB), '--bind', '127.0.0.1'], { cwd: ROOT + 'mesh/static', stdio: 'ignore' });
const dir = mkdtempSync(tmpdir() + '/q4-chrome-');
const proc = spawn(CHROME, ['--headless=new', '--enable-unsafe-webgpu', '--enable-features=Vulkan', `--remote-debugging-port=${PORT}`, `--user-data-dir=${dir}`, '--no-first-run', 'about:blank'], { stdio: 'ignore' });
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const done = () => { try { proc.kill('SIGKILL'); web.kill('SIGKILL'); } catch (e) {} setTimeout(() => { try { rmSync(dir, { recursive: true, force: true }); } catch (e) {} process.exit(fails ? 1 : 0); }, 800); };
setTimeout(() => { console.log('FAIL: over 3 minutes'); fails++; done(); }, 180000).unref();
try {
  let list;
  for (let i = 0; i < 60; i++) { try { list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); if (list.some((t) => t.type === 'page')) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(list.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pending = new Map();
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
  const cdp = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async (expr) => { const r = await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
    return r.result && r.result.exceptionDetails ? { error: JSON.stringify(r.result.exceptionDetails).slice(0, 400) } : r.result.result.value; };
  await cdp('Page.navigate', { url: `http://127.0.0.1:${WEB}/` }); await sleep(800);
  const run = (vocab, H, passes) => ev(`(async () => {
    const { makeQ4Scorer, PHONE } = await import('/pagehost.mjs');
    if (!navigator.gpu) return { error: 'no WebGPU here' };
    const ad = await navigator.gpu.requestAdapter(); if (!ad) return { error: 'no adapter' };
    const device = await ad.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize } });
    const vocab = ${vocab}, H = ${H}, G = PHONE.group, groups = H / G;
    let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
    const q = new Uint8Array(vocab * H / 2); for (let i = 0; i < q.length; i++) q[i] = (rnd() * 256) | 0;
    const scale = new Float32Array(vocab * groups); for (let i = 0; i < scale.length; i++) scale[i] = 0.002 + rnd() * 0.01;
    const n = new Float32Array(H); for (let i = 0; i < H; i++) n[i] = rnd() * 2 - 1;
    // the processor pass (makeEdges' loop), for a sample of rows and the finalists
    const cpuRow = (v) => { let s = 0; const qb = (v * H) >> 1, sb = v * groups;
      for (let g = 0; g < groups; g++) { let t = 0; const o = qb + ((g * G) >> 1), ni = g * G;
        for (let i = 0; i < G / 2; i++) { const b = q[o + i]; t += ((b & 15) - 8) * n[ni + 2 * i] + ((b >> 4) - 8) * n[ni + 2 * i + 1]; }
        s += t * scale[sb + g]; } return s; };
    const top = (a, K) => [...a.keys()].sort((x, y) => a[y] - a[x]).slice(0, K);
    const res = {};
    for (const wide of [false, true]) {
      const sc = await makeQ4Scorer(device, { q, scale, vocab, H }, { wide });
      await sc(n);                                         // warm up (pipeline compile)
      const t0 = performance.now(); let out;
      for (let i = 0; i < ${passes}; i++) out = await sc(n);
      const ms = (performance.now() - t0) / ${passes};
      let maxErr = 0, big = 0;
      for (let k = 0; k < 400; k++) { const v = Math.floor(k * vocab / 400); maxErr = Math.max(maxErr, Math.abs(out[v] - cpuRow(v))); big = Math.max(big, Math.abs(cpuRow(v))); }
      res[wide ? 'wide' : 'old'] = { ms: +ms.toFixed(1), maxErr, big, top: top(out, PHONE.finalists) };
    }
    const cpuTop = new Set(top(Float32Array.from({ length: vocab }, (_, v) => res.old.top.includes(v) || res.wide.top.includes(v) ? cpuRow(v) : -Infinity), PHONE.finalists).filter((v) => res.old.top.includes(v) || res.wide.top.includes(v)));
    const same = res.old.top.filter((v) => res.wide.top.includes(v)).length;
    return { adapter: (ad.info && (ad.info.vendor + ' ' + ad.info.architecture)) || '', old: { ms: res.old.ms, maxErr: res.old.maxErr }, wide: { ms: res.wide.ms, maxErr: res.wide.maxErr }, big: res.old.big, sameFinalists: same, K: PHONE.finalists };
  })()`);
  for (const [vocab, H, passes, what] of [[151936, 2048, 20, 'the crew model (151,936 words x 2,048)'], [151936, 1024, 20, 'a small model (151,936 x 1,024)'], [1000, 192, 5, 'a tiny model (1,000 x 192)']]) {
    const r = await run(vocab, H, passes);
    if (r.error) { check(false, `${what}: ${r.error}`); continue; }
    const Tm = await ev("import('/pagehost.mjs').then((m) => ({ ...m.Q4_TIMING }))");
    console.log(`      ${what} on ${r.adapter || 'this chip'}: old ${r.old.ms} ms, wide ${r.wide.ms} ms a word; biggest error vs the processor pass old ${r.old.maxErr.toExponential(1)}, wide ${r.wide.maxErr.toExponential(1)} (scores up to ${r.big.toFixed(2)}); all passes so far: chip work ${(Tm.work / Tm.n).toFixed(1)} ms, reading back ${(Tm.read / Tm.n).toFixed(1)} ms`);
    check(r.wide.maxErr <= Math.max(1e-3, r.big * 1e-4) && r.sameFinalists >= r.K - 1, `${what}: the wide pass gives the processor pass's scores (same finalists ${r.sameFinalists}/${r.K})`);
    if (H === 2048) check(r.wide.ms < r.old.ms, `${what}: the wide pass is faster here (${r.old.ms} -> ${r.wide.ms} ms)`);
  }
} catch (err) { console.log('FAIL ' + (err.stack || err.message)); fails++; }
console.log(fails ? `${fails} FAILED` : 'PHONE GPU PASS: ALL PASS');
done();
