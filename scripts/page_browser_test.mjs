// The real page in real browsers (Decision #184): the exported site (meet/public) served by
// the Worker (Cloudflare's local runner), model files passed through to a test host, three
// separate headless Chrome profiles (three people's browsers, own storage, real WebGPU).
//   1. all three press Contribute: one hosts (nobody is told which), the others carry layers
//   2. a question from the page: same answer as the Python host, streamed
//   3. the hosting browser is closed: another takes over; the same question still answers
//
//   python3 scripts/export_page.py
//   node scripts/page_browser_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';

const [FILES, REF] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(REF, 'utf8')).answers;
const ROOT = new URL('..', import.meta.url).pathname;
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const INVITE = 'test-invite';
const procs = [];

const PORT = 9300 + Math.floor(Math.random() * 300);
const meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-pb-${PORT}`,
  '--var', `INVITE:${INVITE}`, '--var', `FILES_ORIGIN:${FILES}`, '--var', 'FILES_FROM_ORIGIN:1', '--var', 'MAIN_SHARD_MODEL:Qwen3-0.6B', '--var', 'FILES_TOKEN:nodatacentersjustfriends',
  '--var', 'GATHER_MS:3000', '--var', 'HOLD_MS:600000'], { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'] });
procs.push(meet);
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
for (let i = 0; ; i++) {
  try { if ((await fetch(`http://localhost:${PORT}/healthz`)).ok) break; } catch (e) {}
  if (i > 120) { console.log(mlog.slice(-1500)); throw new Error('worker did not start'); }
  await sleep(500);
}
const SITE = `http://localhost:${PORT}`;

class Browser {
  constructor(name, port) { this.name = name; this.port = port; this.id = 0; this.pending = new Map(); this.logs = []; }
  async open() {
    this.dir = mkdtempSync(tmpdir() + '/pb-chrome-');
    this.proc = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${this.port}`, `--user-data-dir=${this.dir}`,
      '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu', '--enable-features=Vulkan',
      'about:blank'], { stdio: 'ignore' });
    procs.push(this.proc);
    let list;
    for (let i = 0; i < 60; i++) {
      try { list = await (await fetch(`http://127.0.0.1:${this.port}/json/list`)).json(); if (list.some((t) => t.type === 'page')) break; } catch (e) {}
      await sleep(250);
    }
    const page = list.find((t) => t.type === 'page');
    this.ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r) => { this.ws.onopen = r; });
    this.ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id && this.pending.has(m.id)) { this.pending.get(m.id)(m); this.pending.delete(m.id); return; }
      if (m.method === 'Runtime.exceptionThrown') this.logs.push('EXC ' + JSON.stringify(m.params.exceptionDetails).slice(0, 300));
      if (m.method === 'Runtime.consoleAPICalled') this.logs.push((m.params.args || []).map((a) => a.value ?? a.description).join(' ').slice(0, 300));
    };
    await this.send('Runtime.enable');
    await this.send('Page.enable');
    await this.send('Page.navigate', { url: `${SITE}/lite.html?token=${INVITE}` });   // 11-27: the bare page (the front door is the friends app now)
  }
  send(method, params = {}) {
    return new Promise((r) => { const id = ++this.id; this.pending.set(id, r); this.ws.send(JSON.stringify({ id, method, params })); });
  }
  async eval(expr, timeoutMs = 600000) {
    const r = await Promise.race([this.send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }),
                                  sleep(timeoutMs).then(() => ({ result: { result: { value: { error: 'timeout' } } } }))]);
    if (r.result && r.result.exceptionDetails) return { error: JSON.stringify(r.result.exceptionDetails).slice(0, 400) };
    return r.result && r.result.result ? r.result.result.value : r;
  }
  close() { try { this.proc.kill('SIGKILL'); } catch (e) {} setTimeout(() => { try { rmSync(this.dir, { recursive: true, force: true }); } catch (e) {} }, 1000); }
}

const state = (b) => b.eval(`(() => { const c = window.NDC; if (!c) return null; return { role: c.role, host: c.meet && c.meet.host,
  dev: c.dev, score: c.meet && c.meet.score, status: c.fleet && c.fleet.status, devices: c.fleet ? [...c.fleet.devices.keys()] : null,
  text: document.getElementById('role').textContent, sub: document.getElementById('status').textContent }; })()`, 10000);

let exitCode = 1;
const browsers = [];
try {
  for (const [i, name] of ['A', 'B', 'C'].entries()) { const b = new Browser(name, 9600 + PORT % 100 * 3 + i); await b.open(); browsers.push(b); }
  for (let i = 0; i < 80; i++) { if ((await Promise.all(browsers.map(state))).every((s) => s && s.dev)) break; await sleep(250); }
  console.log('pages up:', JSON.stringify(await Promise.all(browsers.map(async (b) => { const s = await state(b); return s && s.text; }))));
  for (const b of browsers) { await b.eval('window.NDC.contribute(); true'); await sleep(1500); }
  const t0 = Date.now();
  let host = null;
  for (let i = 0; i < 600; i++) {
    const ss = await Promise.all(browsers.map(state));
    host = browsers.find((b, j) => ss[j] && ss[j].role === 'host' && ss[j].status === 'ready');
    if (host) break;
    if (i % 20 === 0) console.log('  ', JSON.stringify(ss.map((s) => s && [s.role, s.host, s.status, s.sub].join(' | '))));
    await sleep(1000);
  }
  if (!host) throw new Error('no browser became a ready host');
  console.log(`1. browser ${host.name} hosts, crew ready in ${((Date.now() - t0) / 1000).toFixed(0)} s:`,
              JSON.stringify(await host.eval('window.NDC.fleet.current')));
  const ask = async (b, label) => {
    let fail = 0;
    for (const [prompt, want] of Object.entries(ref).slice(0, 2)) {
      const got = await b.eval(`(async () => { let n = 0; const t = await window.NDC.chat([{ role: 'user', content: ${JSON.stringify(prompt)} }],
        { maxTokens: 24, onText: () => n++ }); return { t: t.trim(), n }; })().catch((e) => ({ error: e.message }))`);
      const ok = got && got.t === want && got.n > 0;
      if (!ok) { fail++; console.log(`   DIFF ${JSON.stringify(got)} vs ${JSON.stringify(want)}`); }
    }
    console.log(`${label}: ${fail ? fail + ' WRONG' : 'same answers as the Python host, streamed'}`);
    return fail;
  };
  let fails = 0;
  const other = browsers.find((b) => b !== host);
  fails += await ask(other, `2. asked from browser ${other.name} (a device page), answered by host ${host.name}`);
  fails += await ask(host, `2b. asked on the host page ${host.name}`);
  // 3. the host's tab closes
  const t1 = Date.now();
  host.close();
  const left = browsers.filter((b) => b !== host);
  let next = null;
  for (let i = 0; i < 600; i++) {
    const ss = await Promise.all(left.map(state));
    next = left.find((b, j) => ss[j] && ss[j].role === 'host' && ss[j].status === 'ready');
    if (next) break;
    if (i % 20 === 0) console.log('  ', JSON.stringify(ss.map((s) => s && [s.role, s.host, s.status, s.sub].join(' | '))));
    await sleep(1000);
  }
  if (!next) { console.log('3. NO NEW HOST after the hosting browser closed'); fails++; }
  else {
    console.log(`3. host ${host.name} closed: browser ${next.name} hosts, ready in ${((Date.now() - t1) / 1000).toFixed(0)} s`);
    fails += await ask(left.find((b) => b !== next) || next, '3b. asked after the host change');
  }
  for (const b of browsers) { const errs = b.logs.filter((l) => /EXC|rror/.test(l)); if (errs.length) console.log(`  ${b.name} errors:`, errs.slice(0, 4)); }
  console.log(fails ? `${fails} FAILED` : 'REAL PAGE IN REAL BROWSERS: ALL PASS');
  exitCode = fails ? 1 : 0;
} catch (e) {
  console.log('FAIL: ' + (e.stack || e.message));
  for (const b of browsers) console.log(`  ${b.name} log:`, b.logs.slice(-8));
} finally {
  for (const b of browsers) b.close();
  meet.kill('SIGTERM');
  setTimeout(() => process.exit(exitCode), 1500);
}
