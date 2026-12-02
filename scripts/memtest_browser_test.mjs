// The memory test in a real browser (11-28): an honest run proves every byte; memory that
// doesn't hold its data (simulated by dropping writes) is caught; the page-memory path too.
// Small sizes on purpose (never a heavy run on a machine serving the crew).
//   node scripts/memtest_browser_test.mjs
import { spawn } from 'node:child_process';
import http from 'node:http';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ROOT = new URL('..', import.meta.url).pathname;
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const page = `<!doctype html><script type=module>
import { memorySpike } from '/shader.js';
window.run = async (mb, broken, gpu) => {
  localStorage.clear();
  const ad = gpu ? await navigator.gpu.requestAdapter() : null;
  const dev = ad ? await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } }) : null;
  if (broken === 'lose' && dev) { const w = dev.queue.writeBuffer.bind(dev.queue); let n = 0; dev.queue.writeBuffer = (b, o, d, ...r) => { if (d.byteLength > 1000 && ++n === 40) dev.destroy(); return w(b, o, d, ...r); }; }
  else if (broken && dev) { const w = dev.queue.writeBuffer.bind(dev.queue); let n = 0; dev.queue.writeBuffer = (b, o, d, ...r) => { if (d.byteLength > 1000 && ++n === 20) return; return w(b, o, d, ...r); }; }
  const said = []; const r = await memorySpike(dev, mb, (t) => said.push(t));
  return { ...r, said: said.filter((t) => !/ of /.test(t)) };
};
// 12-01: same, but keeps what earlier loads left in storage (crash markers, caps)
window.runKeep = async (mb, opts) => {
  const ad = await navigator.gpu.requestAdapter();
  const dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } });
  const said = []; const r = await memorySpike(dev, mb, (t) => said.push(t), undefined, opts);
  try { dev.destroy(); } catch (e) {}
  return { tested_mb: r.tested_mb, ceiling_mb: r.ceiling_mb, said: said.filter((t) => /cut off/.test(t)) };
};
window.probe = async () => {
  const m = await import('/shader.js'); localStorage.clear();
  const said = [];
  const r = await m.probeDevice({ hidden: 1024, heads: 16, kv_heads: 8, head_dim: 128, intermediate: 3072, bits: 8,
    layer_mb: 30, need_mb: 400, spike_max_mb: 2048, ceiling_mb: 2048, say: (t) => said.push(t) });
  return { ms_per_layer: r.ms_per_layer, kind: r.kind, mem: r.mem, webgl: said.some((t) => /WebGL|failed its WebGPU/.test(t)) };
};
window.ready = true;
</script>`;
const srv = http.createServer((req, res) => {
  if (req.url === '/shader.js') { res.writeHead(200, { 'Content-Type': 'text/javascript' }); return res.end(readFileSync(ROOT + 'meet/public/shader.js')); }
  res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(page);
}).listen(0, '127.0.0.1');
await new Promise((r) => srv.on('listening', r));
const PORT = srv.address().port, DBG = 9900 + Math.floor(Math.random() * 90);
const dir = mkdtempSync(tmpdir() + '/memtest-');
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `http://127.0.0.1:${PORT}/`], { stdio: 'ignore' });
let fails = 0;
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 300) } : m.result.result.value);
  for (let i = 0; i < 40 && !(await ev('!!window.ready')); i++) await sleep(250);
  const check = (label, r, okIf) => { const ok = okIf(r); if (!ok) fails++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}: ${JSON.stringify(r)}`); };
  check('GPU, honest, 2 GB', await ev('run(2048, false, true)'), (r) => r.tested_mb === 2048 && r.verified && r.stop === 'ceiling');
  check('GPU, memory that drops data', await ev('run(2048, true, true)'), (r) => r.tested_mb < 2048 && /did not hold/.test(r.stop));
  check('GPU connection dropped at the limit (counts as the limit)', await ev("run(4096, 'lose', true)"), (r) => r.tested_mb === 1024 && /gave up/.test(r.stop));
  check('the full device check (as on a live device) stays on WebGPU and proves memory', await ev('probe()'), (r) => r && r.ms_per_layer > 0 && r.mem && r.mem.tested_mb >= 1024 && r.mem.verified && !r.webgl);
  check('page memory, honest, 512 MB', await ev('run(512, false, false)'), (r) => r.tested_mb === 512 && r.verified);
  // 12-01 (live: a PC reloaded during its memory test came back capped at 4992 MB for a day, and
  // its crew could not form): a reload mid-test is not a crash, for anyone's device
  await ev('localStorage.clear(), true');
  ws.send(JSON.stringify({ id: ++id, method: 'Runtime.evaluate', params: { expression: 'runKeep(4096)', awaitPromise: false } }));
  let mid = null; for (let i = 0; i < 200 && !mid; i++) { mid = await ev("localStorage.getItem('qm_spike')"); if (!mid) await sleep(10); }
  await ev('location.reload(), true'); await sleep(1500);
  for (let i = 0; i < 40 && !(await ev('!!window.ready')); i++) await sleep(250);
  check('reloaded mid-test: no crash marker left, and the next test is not capped', { mid, after: await ev("localStorage.getItem('qm_spike')"), next: await ev('runKeep(1024)') },
    (r) => !!r.mid && r.after === null && r.next.tested_mb === 1024 && !r.next.said.length);
  // a real kill (no pagehide: the marker stays) still caps a phone below where it died
  await ev("localStorage.clear(), localStorage.setItem('qm_spike', '768'), true");
  check('a test that really died still caps the next one below that point', await ev('runKeep(1024)'), (r) => r.tested_mb <= 640 && r.said.length === 1);
  // a computer the crew asks to test higher may pass an old cap
  check('a computer asked to test higher passes an old cap', await ev('runKeep(1024, { ignoreKillCap: true })'), (r) => r.tested_mb === 1024);
  ws.close();
} finally {
  chrome.kill('SIGKILL'); srv.close(); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1000);
}
console.log(fails ? `${fails} FAILED` : 'MEMORY TEST IN A REAL BROWSER: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 1200);
