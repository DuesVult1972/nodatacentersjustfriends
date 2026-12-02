// Contribute end to end (Decision #184; Butch 11-26: "plug and play for anyone by just going
// to site and hitting contribute"). Every simulated browser runs only the Contribute code;
// nothing is told who hosts. Real meeting point (Cloudflare's local runner), real WebRTC
// (node-datachannel), real device page code, the 0.6B test model.
//   1. laptop + 2 phones join: the laptop wins the lease, hosts, answers like the Python host
//   2. a desktop better suited to hosting joins (12-01: its layers are worth less to the crew,
//      so it coordinates and the faster laptop carries): after the hold the laptop drains and
//      hands over; everyone relinks to the desktop; same answers
//   3. the desktop vanishes: the lease falls back to the laptop; same answers
//
//   node scripts/contribute_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, unlinkSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { createRequire } from 'node:module';

const [ORIGIN, REF] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(REF, 'utf8')).answers;
const ROOT = new URL('..', import.meta.url).pathname;
const require = createRequire(ROOT + 'scripts/package.json');
const { RTCPeerConnection } = await import(require.resolve('node-datachannel/polyfill'));
globalThis.RTCPeerConnection = RTCPeerConnection;
// RELAY=1: as if no direct link could open (some home networks): everything goes through the meeting point
if (process.env.RELAY) globalThis.NDC_RELAY_ONLY = true;
// 12-02: relayed links send raw bytes (counted), not base64 inside JSON
const relayCount = { bin: 0, b64: 0 };
if (process.env.RELAY) {
  const { MeetClient } = await import(new URL('../mesh/static/meetclient.mjs', import.meta.url).pathname);
  const sb = MeetClient.prototype._sendBin, ss = MeetClient.prototype._send;
  MeetClient.prototype._sendBin = function (...a) { relayCount.bin++; return sb.apply(this, a); };
  MeetClient.prototype._send = function (m) { if (m && m.op === 'relay' && m.b) relayCount.b64++; return ss.call(this, m); };
  globalThis.__relayCount = relayCount;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
globalThis.window = globalThis;
globalThis.location = new URL(ORIGIN + '/worker');
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), ORIGIN), o);
const store = {};
// the simulated browsers share one process: a real browser's own crash markers (a memory
// test cut off mid-way) must not leak between them, or one page's test in progress looks
// like a crash to the next page measured at the same time
const PER_BROWSER = new Set(['qm_spike', 'qm_spike_cap']);
globalThis.localStorage = { getItem: (k) => (PER_BROWSER.has(k) ? null : k in store ? store[k] : null),
  setItem: (k, v) => { if (!PER_BROWSER.has(k)) store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0 }, configurable: true }); } catch (e) {}

const PORT = 8900 + Math.floor(Math.random() * 300);
const meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-ct-${PORT}`,
  '--var', 'GATHER_MS:500', '--var', 'TICK_MS:250', '--var', 'TTL_MS:15000', '--var', 'HOLD_MS:3000', '--var', 'DRAIN_MS:15000', '--var', 'QUIET_MS:2000', '--var', 'MARGIN:0.25'],
  { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'] });
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
for (let i = 0; ; i++) {
  try { if ((await realFetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {}
  if (i > 120) { console.log(mlog.slice(-1500)); throw new Error('meeting point did not start'); }
  await sleep(500);
}
const MEET = `ws://127.0.0.1:${PORT}/meet?token=nodatacentersjustfriends`;
const CREW = `http://127.0.0.1:${PORT}/crew?token=nodatacentersjustfriends`;   // 11-27: through the directory

let exitCode = 1;
const people = {};
try {
  const dir = mkdtempSync(tmpdir() + '/ct-');
  writeFileSync(`${dir}/shader.mjs`, await (await realFetch(ORIGIN + '/shader.js')).text());
  const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
  const { loadEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
  const { Contributor } = await import(ROOT + 'mesh/static/contribute.mjs');
  const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
  const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());
  const model = await (await realFetch(ORIGIN + '/host/model')).json();
  const mb = Math.floor(12 * model.layer_bytes / 1e6) + 1;            // each device holds 12 layers
  const budgets = Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb]));
  const hostKit = async () => ({ model, edges: await loadEdges('', fetch), tok, chatPrompt: tokMod.chatPrompt,
    makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }) });
  const events = [];
  const SHOW = ['contribute_host', 'contribute_handover', 'contribute_linked', 'contribute_host_stopped', 'plan', 'chat_ready', 'worker_lost', 'plan_waiting'];
  // what each browser "measures" (the score formula is the real one)
  const FACTS = {
    laptop: { webgpu: true, memoryMb: 8192, msPerLayer: 20, uploadMbps: 10, plugged: true },
    // 12-01 (Butch: fast devices shouldn't get stuck hosting): the host is the device whose layers
    // matter least, so the one that takes over is the smaller, slower desktop
    desktop: { webgpu: true, memoryMb: 4096, msPerLayer: 30, uploadMbps: 20, plugged: true },
    'phone-a': { webgpu: false, mobile: true }, 'phone-b': { webgpu: false, mobile: true },
  };
  function join(name) {
    const c = new Contributor({ meetUrl: MEET, crewUrl: CREW, dev: name, name, page, hostKit, measure: async () => FACTS[name],
      rescoreMs: 1000, relinkMs: 500,
      fleetOpts: { budgets, hostMax: 4, workers: 2, settleMs: 800, spikeMaxMb: 400, upgrade: { gain: 0.15, holdMs: 1e9, everyMs: 1e9 } },
      log: (e) => { e.who = name; e.t = Date.now(); events.push(e); if (SHOW.includes(e.event)) console.log(`  [${name}] ${JSON.stringify(e).slice(0, 200)}`); } });
    people[name] = c;
    return c.start();
  }
  const hostNow = () => Object.values(people).find((c) => c.role === 'host' && c.fleet);
  async function untilReady(label, ms = 180000) {
    const end = Date.now() + ms;
    while (Date.now() < end) {
      const h = hostNow();
      if (h && h.fleet.coordinator && h.fleet.status === 'ready') return h;
      await sleep(250);
    }
    const h = hostNow();
    throw new Error(`${label}: no ready host (host ${h && h.dev}, status ${h && h.fleet.status})`);
  }
  async function ask(label) {
    const h = await untilReady(label);
    let fail = 0;
    for (const [prompt, want] of Object.entries(ref)) {
      const ids = tok.encode(tokMod.chatPrompt([{ role: 'user', content: prompt }]));
      const { ids: out } = await h.ask(ids, 24);
      const dec = tok.decoder(); const text = out.map((i) => dec(i)).join('').trim();
      if (text !== want) { fail++; console.log(`  DIFF ${JSON.stringify(text)} vs ${JSON.stringify(want)}`); }
    }
    console.log(`${label}: host ${h.dev}, ${fail ? fail + ' DIFFERENT' : 'all 3 same as the Python host'}`);
    return fail;
  }
  // a person who only chats (never pressed Contribute): asks go to whoever hosts
  async function chatCheck(label, who) {
    const c = people[who];
    let fail = 0;
    for (const [prompt, want] of Object.entries(ref).slice(0, 2)) {
      let streamed = 0;
      const text = (await c.chat([{ role: 'user', content: prompt }], { maxTokens: 24, onText: () => { streamed++; } })).trim();
      if (text !== want) { fail++; console.log(`  CHAT DIFF ${JSON.stringify(text)} vs ${JSON.stringify(want)}`); }
      if (!streamed) { fail++; console.log('  CHAT: no words streamed'); }
    }
    console.log(`${label}: ${who} asked through host ${hostNow() && hostNow().dev}: ${fail ? fail + ' WRONG' : 'same answers, streamed'}`);
    return fail;
  }
  let fails = 0;
  const t0 = Date.now();
  // the simulated pages share one localStorage: join one at a time (each gets measured)
  const measured = (n) => events.filter((e) => e.event === 'device_measured').length >= n;
  await join('laptop'); await sleep(1500);
  await join('phone-a'); for (let i = 0; i < 400 && !measured(1); i++) await sleep(250);
  await join('phone-b'); for (let i = 0; i < 400 && !measured(2); i++) await sleep(250);
  fails += await ask(`1. laptop + 2 phones (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
  if (process.env.RELAY) {   // 11-27: the links really went through the meeting point
    const relayed = ['phone-a', 'phone-b'].every((n) => people[n].link && people[n].link.relay);
    console.log(`  relayed links: ${relayed ? 'yes, both phones link to the host through the meeting point' : 'NO'}`);
    if (!relayed) fails++;
  }
  people.visitor = new Contributor({ meetUrl: MEET, crewUrl: CREW, dev: 'visitor', name: 'visitor', page, hostKit, contribute: false,
    measure: async () => ({ webgpu: true, memoryMb: 32768, msPerLayer: 2, uploadMbps: 50 }),   // strong, but only chatting
    log: (e) => { e.who = 'visitor'; e.t = Date.now(); events.push(e); } });
  await people.visitor.start();
  fails += await chatCheck('1b. chat', 'visitor');
  fails += await chatCheck('1c. chat', 'phone-a');
  if (people.visitor.role !== 'visitor' || hostNow().dev !== 'laptop') { console.log('  a visitor must never host or carry'); fails++; }
  // a question in flight while the host changes: re-asked on the new host, same answer
  const inflight = people.visitor.chat([{ role: 'user', content: Object.keys(ref)[0] }], { maxTokens: 24 });
  if (hostNow().dev !== 'laptop') { console.log('  WRONG HOST: the laptop should host'); fails++; }

  // 2. a device better suited to hosting joins: takes over after the hold, with a drain
  const t1 = Date.now();
  await join('desktop');
  for (let i = 0; i < 400 && !(hostNow() && hostNow().dev === 'desktop'); i++) await sleep(250);
  if (!(hostNow() && hostNow().dev === 'desktop')) { console.log('  NO TAKEOVER: the desktop never became host'); fails++; }
  else {
    const drained = events.some((e) => e.event === 'contribute_handover' && e.who === 'laptop');
    console.log(`  desktop took over in ${((Date.now() - t1) / 1000).toFixed(1)} s (${drained ? 'laptop drained + handed over' : 'NO handover message'})`);
    if (!drained) fails++;
    const got = (await inflight).trim();
    if (got !== Object.values(ref)[0]) { console.log(`  IN-FLIGHT CHAT DIFF ${JSON.stringify(got)}`); fails++; }
    else console.log('  a question asked during the takeover: answered, same text');
    fails += await ask('2. after the takeover (desktop hosts: laptop + phones carry)');
    fails += await chatCheck('2b. chat', 'visitor');
    const hosts = Object.values(people).filter((c) => c.role === 'host').map((c) => c.dev);
    if (hosts.length !== 1) { console.log(`  TWO HOSTS: ${hosts}`); fails++; }
  }

  // 3. the host vanishes (tab closed): the lease falls back to the laptop
  const t2 = Date.now();
  people.desktop.stop(); delete people.desktop;
  await untilReady('3. after the desktop left');
  console.log(`  back on the laptop and ready in ${((Date.now() - t2) / 1000).toFixed(1)} s`);
  fails += await ask('3. after the desktop left');
  fails += await chatCheck('3b. chat', 'visitor');
  if (hostNow().dev !== 'laptop') { console.log('  WRONG HOST after the host left'); fails++; }

  // chain mode is the only way (11-27): it must really have run, never fallen back
  { const on = events.filter((e) => e.event === 'chain_on').length, off = events.filter((e) => e.event === 'chain_off');
    console.log(`  chain mode: ${on && !off.length ? 'used, no fallback' : 'NOT USED' + (off.length ? ' (' + off[0].why + ')' : '')}`);
    if (!on || off.length) fails++; }
  if (process.env.RELAY) {
    const rc = globalThis.__relayCount;
    console.log(`  relayed binary messages: ${rc.bin} as raw bytes, ${rc.b64} as base64 text`);
    if (!(rc.bin > 0 && rc.b64 === 0)) { console.log('  FAIL relayed links should send raw bytes only'); fails++; }
  }
  console.log(fails ? `${fails} FAILED` : 'CONTRIBUTE: ALL PASS');
  exitCode = fails ? 1 : 0;
} catch (e) {
  console.log('FAIL: ' + (e.stack || e.message));
} finally {
  for (const c of Object.values(people)) c.stop();
  meet.kill('SIGTERM');
  setTimeout(() => process.exit(exitCode), 500);
}
