// The compact kit's 4-bit pass on the graphics chip gives the same finalists and the same word as
// the JS pass (11-29), in a real browser, from the local site's copy of the kit.
//   node scripts/q4gpu_browser_test.mjs http://localhost:<port> <invite>
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const [SITE, INVITE] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DBG = 9530 + Math.floor(Math.random() * 40), dir = mkdtempSync(tmpdir() + '/q4gpu-');
const ch = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `${SITE}/lite.html?token=${INVITE}`], { stdio: 'ignore' });
let fails = 0;
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 500) } : m.result.result.value);
  await sleep(3000);
  const r = await ev(`(async () => {
    const ph = await import('/static/pagehost.mjs');
    const kit = await ph.sitePhoneKit('Qwen3-30B-A3B-2507-AWQ.q4', {});
    const ad = await navigator.gpu.requestAdapter(); const dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } });
    const scorer = await ph.makeQ4Scorer(dev, kit.head);
    const noLookups = () => Promise.reject(new Error('offline test: no lookups'));
    const cpu = ph.makePhoneEdges({ ...kit, readRows: noLookups });
    const gpu = ph.makePhoneEdges({ ...kit, readRows: noLookups, scorer });
    const H = kit.head.H, out = [];
    let tg = 0, tc = 0;
    { const h0 = new Float32Array(H).fill(0.5); await cpu.next(h0); await gpu.next(h0); }   // warm up (shader compile)
    const tScore = performance.now(); for (let i = 0; i < 5; i++) await scorer(new Float32Array(H).fill(0.1 * i)); const scoreMs = (performance.now() - tScore) / 5;
    for (let k = 0; k < 6; k++) {
      const h = new Float32Array(H); for (let i = 0; i < H; i++) h[i] = Math.sin(i * (0.37 + k * 0.11)) * (2 + k);
      let t0 = performance.now(); const a = await cpu.next(h); tc += performance.now() - t0;
      t0 = performance.now(); const b = await gpu.next(h); tg += performance.now() - t0;
      out.push([a, b]);
    }
    return { same: out.every(([a, b]) => a === b), picks: out, cpu_ms: +(tc / 6).toFixed(1), gpu_ms: +(tg / 6).toFixed(1), scorer_only_ms: +scoreMs.toFixed(1) };
  })()`);
  console.log(JSON.stringify(r));
  const ok = r && r.same && r.gpu_ms < r.cpu_ms / 4;
  console.log(`${ok ? 'ok  ' : 'FAIL'} the graphics chip picks the same words, much faster (${r && r.gpu_ms} ms vs ${r && r.cpu_ms} ms a word)`); if (!ok) fails++;
  ws.close();
} finally { ch.kill('SIGKILL'); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1500); }
console.log(fails ? `${fails} FAILED` : 'Q4 ON THE GRAPHICS CHIP: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 2000);
