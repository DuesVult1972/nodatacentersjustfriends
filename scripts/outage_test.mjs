// Decentralizing, step 1 (docs/DECENTRALIZE.md): a crew outlives its meeting point. The
// meeting point goes down for a minute (longer than a lease); the crew keeps answering over its
// own WebRTC links, and when the meeting point comes back nothing is rebuilt.
//   node scripts/outage_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
// (setup below is shared with contribute_test.mjs)
// Contribute end to end (Decision #184; Butch 11-26: "plug and play for anyone by just going
// to site and hitting contribute"). Every simulated browser runs only the Contribute code;
// nothing is told who hosts. Real meeting point (Cloudflare's local runner), real WebRTC
// (node-datachannel), real device page code, the 0.6B test model.
//   1. laptop + 2 phones join: the laptop wins the lease, hosts, answers like the Python host
//   2. a stronger desktop joins: after the hold the laptop drains and hands over; everyone
//      relinks to the desktop; same answers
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
let meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-ct-${PORT}`,
  '--var', 'GATHER_MS:500', '--var', 'TICK_MS:250', '--var', 'TTL_MS:15000', '--var', 'HOLD_MS:3000', '--var', 'DRAIN_MS:15000', '--var', 'QUIET_MS:2000', '--var', 'MARGIN:0.25'],
  { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true });
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
for (let i = 0; ; i++) {
  try { if ((await realFetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {}
  if (i > 120) { console.log(mlog.slice(-1500)); throw new Error('meeting point did not start'); }
  await sleep(500);
}
const MEET = `ws://127.0.0.1:${PORT}/meet?token=nodatacentersjustfriends`;
const CREW = `http://127.0.0.1:${PORT}/crew?token=nodatacentersjustfriends`;   // 11-27: through the directory


const ARGS = meet.spawnargs.slice(1);
const startMeet = () => { meet = spawn('npx', ARGS, { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true }); meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; }); };
const killMeet = () => { try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {} };
setTimeout(() => { console.log('FAIL: over 6 minutes'); killMeet(); process.exit(1); }, 360000).unref();
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const people = {};
try {
  const dir = mkdtempSync(tmpdir() + '/ot-');
  writeFileSync(`${dir}/shader.mjs`, await (await realFetch(ORIGIN + '/shader.js')).text());
  const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
  const { loadEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
  const { Contributor } = await import(ROOT + 'mesh/static/contribute.mjs');
  const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
  const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());
  const model = await (await realFetch(ORIGIN + '/host/model')).json();
  const mb = Math.floor(12 * model.layer_bytes / 1e6) + 1;
  const budgets = Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb]));
  const hostKit = async () => ({ model, edges: await loadEdges('', fetch), tok, chatPrompt: tokMod.chatPrompt,
    makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }) });
  const events = [];
  const FACTS = { laptop: { webgpu: true, memoryMb: 8192, msPerLayer: 20, plugged: true }, phone: { webgpu: false, mobile: true } };
  const join = (name, kind, contribute = true) => {
    const c = new Contributor({ meetUrl: MEET, crewUrl: CREW, dev: name, name, page, hostKit, contribute, measure: async () => FACTS[kind],
      rescoreMs: 1000, relinkMs: 500,
      fleetOpts: { budgets, hostMax: 4, workers: 2, settleMs: 800, spikeMaxMb: 400, upgrade: { gain: 0.15, holdMs: 1e9, everyMs: 1e9 } },
      log: (e) => { e.who = name; e.t = Date.now(); events.push(e); if (process.env.DEBUG && /chain|plan|ready|restart|lost|host|error|fail/.test(e.event)) console.log(`  [${name}] ${JSON.stringify(e).slice(0, 220)}`); } });
    people[name] = c; return c.start();
  };
  const measured = (n) => events.filter((e) => e.event === 'device_measured').length >= n;
  await join('laptop', 'laptop'); await sleep(1500);
  await join('phone', 'phone'); for (let i = 0; i < 400 && !measured(1); i++) await sleep(250);
  for (let i = 0; i < 720 && !(people.laptop.fleet && people.laptop.fleet.status === 'ready'); i++) await sleep(250);
  await join('visitor', 'laptop', false);
  for (let i = 0; i < 80 && !people.visitor.meet.host; i++) await sleep(250);
  const [prompt, want] = Object.entries(ref)[0];
  const askVisitor = async () => (await people.visitor.chat([{ role: 'user', content: prompt }], { maxTokens: 24, tries: 1 })).trim();
  check((await askVisitor()) === want, 'before: the crew answers a visitor');
  const plans = () => events.filter((e) => e.event === 'plan').length;
  const plansBefore = plans();
  // the meeting point goes down for 60 s (a lease is 15 s)
  killMeet();
  console.log('     meeting point down');
  await sleep(25000);
  check((await askVisitor()) === want, '25 s into the outage: the visitor still gets the same answer over the crew\'s own links');
  await sleep(35000);
  check((await askVisitor()) === want, '60 s into the outage: still answering');
  check(people.laptop.role === 'host' && people.phone.role === 'device', 'nobody changed roles while the meeting point was gone');
  startMeet();
  for (let i = 0; i < 160; i++) { try { if ((await realFetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {} await sleep(250); }
  console.log('     meeting point back');
  // pages retry on a backoff (up to 30 s after a long outage): wait for them
  for (let i = 0; i < 180 && !(people.laptop.meet.host === 'laptop' && people.phone.meet.host === 'laptop'); i++) await sleep(250);
  check(people.laptop.meet.host === 'laptop' && people.phone.meet.host === 'laptop', 'when it comes back, the same host holds the lease again');
  check(plans() === plansBefore, `the crew was never rebuilt (plans before ${plansBefore}, after ${plans()})`);
  check((await askVisitor()) === want, 'after: same answers');
} catch (e) { console.log('FAIL ' + (e.stack || e.message)); fails++; }
for (const c of Object.values(people)) { try { c.stop(); } catch (e) {} }
killMeet();
console.log(fails ? `${fails} FAILED` : 'OUTAGE: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 500);
