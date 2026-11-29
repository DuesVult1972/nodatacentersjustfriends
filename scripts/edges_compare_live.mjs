// The output layer (picks the next word) on the graphics chip vs the processor, real 30B edges
// from Hugging Face (11-28: crew answers came back empty from every asker).
import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir, homedir } from 'node:os';
const SITE = 'https://nodatacentersjustfriends.com';
const TOKEN = readFileSync(homedir() + '/.nodatacentersjustfriends/online/invite_token', 'utf8').trim().slice(0, 100);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DBG = 9590 + Math.floor(Math.random() * 40), dir = mkdtempSync(tmpdir() + '/edges-');
const ch = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `${SITE}/lite.html?token=${encodeURIComponent(TOKEN)}`], { stdio: 'ignore' });
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 600) } : m.result.result.value);
  await sleep(3000);
  console.log(JSON.stringify(await ev(`(async () => {
    const ph = await import('/static/pagehost.mjs');
    const ad = await navigator.gpu.requestAdapter(); const dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } });
    const cpu = await ph.loadEdges('', fetch, null, { model: 'Qwen3-30B-A3B-2507-AWQ.q4' });
    const gpu = await ph.loadEdges('', fetch, dev, { model: 'Qwen3-30B-A3B-2507-AWQ.q4' });
    const H = cpu.hidden; let s = 7; const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648 - 0.5; };
    const out = [];
    // real-looking inputs: the embedding of a word, run through nothing (its own row), plus random
    for (const id of [785, 12095, 151644, 3838]) { const h = cpu.embed(id); out.push([id, await cpu.next(h), await gpu.next(h)]); }
    for (let k = 0; k < 4; k++) { const h = new Float32Array(H); for (let i = 0; i < H; i++) h[i] = rnd() * 40; out.push(['rand' + k, await cpu.next(h), await gpu.next(h)]); }
    return { gpu_edges: !!gpu.gpu, results: out, same: out.every(([, a, b]) => a === b) };
  })()`)));
} finally { ch.kill('SIGKILL'); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1500); }
setTimeout(() => process.exit(0), 2000);
