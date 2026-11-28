// The meeting-point socket survives what broke the 11-26 takeover test (11-27):
//   1. the host page's main thread is stuck for longer than its lease: the socket worker
//      keeps renewing, so the lease does not move (it used to lapse every 15 s)
//   2. a deploy (the meeting point restarts with new code): every page reconnects by itself,
//      is told to reload, and the host keeps its lease through the restart
//   3. a host whose page is truly stuck (no beat for 90 s) is not kept alive by its worker
//      (checked by running the worker source with the beat stopped)
//   node scripts/meet_reconnect_test.mjs
import { spawn } from 'node:child_process';
import { Worker as NodeWorker } from 'node:worker_threads';

const ROOT = new URL('..', import.meta.url).pathname;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const { MeetClient, SOCKET_WORKER } = await import(ROOT + 'mesh/static/meetclient.mjs');

// the browser's Worker + Blob URL, with Node's worker_threads running the same source
globalThis.Worker = class {
  constructor() {
    const src = `const { parentPort } = require('node:worker_threads');
      globalThis.postMessage = (m) => parentPort.postMessage(m);
      ${SOCKET_WORKER}
      parentPort.on('message', (d) => onmessage({ data: d }));`;
    this.w = new NodeWorker(src, { eval: true });
    this.w.on('message', (m) => this.onmessage && this.onmessage({ data: m }));
  }
  postMessage(m) { this.w.postMessage(m); }
  terminate() { this.w.terminate(); }
};
URL.createObjectURL = () => 'blob:test';

const PORT = 9100 + Math.floor(Math.random() * 300);
const TTL = 12000;
let meet = null, mlog = '';
async function startMeet(code) {
  meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-rc-${PORT}`,
    '--var', 'GATHER_MS:300', '--var', 'TICK_MS:250', '--var', `TTL_MS:${TTL}`, '--var', 'HOLD_MS:600000',
    '--var', `CODE_VERSION:${code}`], { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true });
  meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
  for (let i = 0; ; i++) {
    try { if ((await fetch(`http://127.0.0.1:${PORT}/healthz`)).ok) return; } catch (e) {}
    if (i > 120) { console.log(mlog.slice(-1500)); throw new Error('meeting point did not start'); }
    await sleep(250);
  }
}
// the whole group (npx -> wrangler -> workerd), so the port is free for the restart
const stopMeet = async () => {
  try { process.kill(-meet.pid, 'SIGTERM'); } catch (e) {}
  for (let i = 0; i < 40; i++) { try { await fetch(`http://127.0.0.1:${PORT}/healthz`); } catch (e) { return; } await sleep(250); }
  try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {}
  await sleep(500);
};
setTimeout(() => { console.log('FAIL: test took over 4 minutes'); try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {} process.exit(1); }, 240000).unref();

let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const pages = [];
try {
  await startMeet('v1');
  const URL_ = `ws://127.0.0.1:${PORT}/meet?token=nodatacentersjustfriends`;
  const mk = (dev, score) => {
    const p = { dev, hosts: [], reloads: 0, reconnects: 0 };
    p.m = new MeetClient({ url: URL_, dev, code: 'v1', name: dev, score, retryMs: 300, retryMaxMs: 2000,
                           onHost: (h) => p.hosts.push(h.dev) });
    p.m.onReload = () => { p.reloads++; };
    p.m.onReconnect = () => { p.reconnects++; };
    pages.push(p);
    return p;
  };
  const A = mk('hostpage1', 50), B = mk('device001', 5);
  await Promise.all([A.m.ready, B.m.ready]);
  for (let i = 0; i < 40 && A.m.host !== A.dev; i++) await sleep(250);
  check(A.m.isHost && B.m.host === A.dev, 'A hosts');
  check(!!A.m.ws.renew, 'the socket runs in a worker');

  // 1. A's main thread is stuck longer than the lease
  const before = B.hosts.length;
  const t = Date.now();
  while (Date.now() - t < TTL * 1.6) { /* busy: no timers, no messages on this thread */ }
  await sleep(1500);
  if (process.env.DEBUG) console.log('     after the stall:', JSON.stringify({ aHost: A.m.host, bHost: B.m.host, bHosts: B.hosts.slice(before), aHosts: A.hosts, epoch: A.m.epoch }));
  check(A.m.isHost && B.m.host === A.dev && B.hosts.length === before,
        `main thread stuck ${(TTL * 1.6 / 1000).toFixed(0)} s (lease ${TTL / 1000} s): the lease stayed with A`);

  // 2. a deploy: the meeting point restarts with new code
  const hb = B.hosts.length;
  console.log('     restarting the meeting point with new code (a deploy)');
  await stopMeet();
  await startMeet('v2');
  for (let i = 0; i < 60 && (A.reconnects < 1 || B.reconnects < 1); i++) await sleep(250);
  check(A.reconnects >= 1 && B.reconnects >= 1, 'both pages reconnected by themselves after the restart');
  for (let i = 0; i < 20 && (A.reloads < 1 || B.reloads < 1); i++) await sleep(250);
  check(A.reloads >= 1 && B.reloads >= 1, 'both were told to reload (old code)');
  await sleep(TTL + 2000);
  check(A.m.isHost && B.m.host === A.dev && !B.hosts.slice(hb).some((h) => h !== A.dev),
        'A still hosts after the restart (the lease waited for it)');

  // 4. A's page closes for good: the lease moves within the lease time
  const t2 = Date.now();
  A.m.close();
  for (let i = 0; i < 120 && B.m.host === A.dev; i++) await sleep(250);
  check(B.m.isHost, `A gone: B hosts after ${((Date.now() - t2) / 1000).toFixed(1)} s`);
} catch (e) {
  console.log('FAIL ' + (e.stack || e.message)); fails++;
} finally {
  for (const p of pages) { try { p.m.close(); } catch (e) {} }
  if (meet) await stopMeet();
}

// 3. the worker alone: no beat for 90 s -> it stops renewing (fake clock)
{
  const sent = [];
  let now = 1e12, tick = null;
  const ctx = { postMessage: () => {}, Date: { now: () => now },
                setInterval: (f) => { tick = f; return 1; }, clearInterval: () => { tick = null; },
                WebSocket: class { constructor() { this.readyState = 1; } send(d) { sent.push(d); } close() {} } };
  const run = new Function(...Object.keys(ctx), SOCKET_WORKER + '; return (m) => onmessage({ data: m });');
  const post = run(...Object.values(ctx));
  post({ t: 'open', url: 'ws://x' });
  post({ t: 'beat' });
  post({ t: 'renew', want: { epoch: 3, every: 4000 } });
  tick(); now += 60000; tick();
  const alive = sent.length;
  now += 31000; tick(); tick();
  check(alive === 2 && sent.length === 2, 'a page that stops beating for 90 s is not kept as host by its worker');
}
console.log(fails ? `${fails} FAILED` : 'MEETING-POINT SOCKET: ALL PASS');
process.exit(fails ? 1 : 0);
