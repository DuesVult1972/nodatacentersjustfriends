// Two models at once (11-27, checklist "Model diversity"; Butch: "can we test this small with
// 0.6b or 1.7b models?"). Two crews, one per model, each built only by the Contribute code; the
// directory keeps them apart; every file goes through the meeting point's per-model routing;
// visitors ask each model and get that model's exact answers.
//   (test hosts) mesh.cli host --model models/Qwen3-0.6B --port 8795 ; ... Qwen3-1.7B --port 8796
//   node scripts/models_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json http://127.0.0.1:8796 /tmp/qm-sim17/reference.json
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, unlinkSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { createRequire } from 'node:module';

const [O6, R6, O17, R17, KEY = 'Qwen3-1.7B'] = process.argv.slice(2);   // KEY: the second model's name (a 2nd copy of the 0.6B when disk is short)
const refs = { default: JSON.parse(readFileSync(R6, 'utf8')).answers, [KEY]: JSON.parse(readFileSync(R17, 'utf8')).answers };
const ROOT = new URL('..', import.meta.url).pathname;
const require = createRequire(ROOT + 'scripts/package.json');
const { RTCPeerConnection } = await import(require.resolve('node-datachannel/polyfill'));
globalThis.RTCPeerConnection = RTCPeerConnection;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const TOKEN = 'nodatacentersjustfriends';
const PORT = 9700 + Math.floor(Math.random() * 200);
const BASE = `http://127.0.0.1:${PORT}`;
globalThis.window = globalThis;
globalThis.location = new URL(BASE + '/');
const realFetch = globalThis.fetch;
// every request a page makes goes to the meeting point (as on the real site), with the invite
globalThis.fetch = (u, o = {}) => {
  const url = new URL(String(u), BASE);
  if (url.origin === BASE) { const h = new Headers(o.headers || {}); h.set('X-NDC-Token', TOKEN); return realFetch(url, { ...o, headers: h }); }
  return realFetch(url, o);
};
const store = {};
const PER_BROWSER = new Set(['qm_spike', 'qm_spike_cap']);
globalThis.localStorage = { getItem: (k) => (PER_BROWSER.has(k) ? null : k in store ? store[k] : null),
  setItem: (k, v) => { if (!PER_BROWSER.has(k)) store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0 }, configurable: true }); } catch (e) {}

const MODELS = JSON.stringify({ [KEY]: { origin: O17, label: KEY } });
const meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-mt-${PORT}`,
  '--var', 'GATHER_MS:500', '--var', 'TICK_MS:250', '--var', 'TTL_MS:15000', '--var', 'HOLD_MS:600000', '--var', 'REPORT_MS:500',
  '--var', `FILES_ORIGIN:${O6}`, '--var', `FILES_TOKEN:${TOKEN}`, '--var', `MODELS:${MODELS}`, '--var', 'MODEL_LABEL:Qwen3 0.6B'],
  { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true });
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
const kill = () => { try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {} };
setTimeout(() => { console.log('FAIL: over 4 minutes'); kill(); process.exit(1); }, 240000).unref();
for (let i = 0; ; i++) {
  try { if ((await realFetch(`${BASE}/healthz`)).ok) break; } catch (e) {}
  if (i > 160) { console.log(mlog.slice(-1500)); kill(); throw new Error('meeting point did not start'); }
  await sleep(250);
}
const MEET = `ws://127.0.0.1:${PORT}/meet?token=${TOKEN}`;
const CREW = `${BASE}/crew?token=${TOKEN}`;
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const people = {};
try {
  const dir = mkdtempSync(tmpdir() + '/mt-');
  writeFileSync(`${dir}/shader.mjs`, await (await realFetch(O6 + '/shader.js')).text());
  const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
  const { loadEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
  const { Contributor } = await import(ROOT + 'mesh/static/contribute.mjs');
  const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
  // the page's host kit, as contribute_app builds it: the model's files through the meeting point
  const kits = {};
  const hostKit = async (which) => {
    if (kits[which]) return kits[which];
    const mf = (u, o) => fetch(which !== 'default' ? u + (u.includes('?') ? '&' : '?') + 'model=' + encodeURIComponent(which) : u, o);
    const model = await (await mf('/host/model')).json();
    const tok = tokMod.makeTokenizer(await (await mf('/host/tokenizer.json')).json());
    return (kits[which] = { model, tok, chatPrompt: tokMod.chatPrompt, edges: await loadEdges('', mf),
      makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }) });
  };
  const m6 = await (await fetch('/host/model')).json();
  const m17 = await (await fetch('/host/model?model=' + KEY)).json();
  check(m6.model_id === 'Qwen3-0.6B' && m17.model_id === KEY, `each model's files come from its own origin (${m6.model_id}, ${m17.model_id})`);
  const budgetsFor = (m) => { const mb = Math.floor(12 * m.layer_bytes / 1e6) + 1; return Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb])); };
  const FACTS = { laptop: { webgpu: true, memoryMb: 8192, msPerLayer: 20, plugged: true }, phone: { webgpu: false, mobile: true } };
  const events = [];
  function join(name, kind, model, contribute = true) {
    const c = new Contributor({ meetUrl: MEET, crewUrl: CREW, model, dev: name, name, page, hostKit, contribute, measure: async () => FACTS[kind],
      rescoreMs: 1000, relinkMs: 500,
      fleetOpts: { budgets: budgetsFor(model === 'default' ? m6 : m17), hostMax: 4, workers: 2, settleMs: 800, spikeMaxMb: 400, upgrade: { gain: 0.15, holdMs: 1e9, everyMs: 1e9 } },
      log: (e) => { e.who = name; events.push(e); if (['contribute_host_failed', 'chat_ready', 'crew_assigned', 'plan_waiting', 'probe_failed'].includes(e.event) || (e.event === 'contribute_host' && !globalThis.__seen?.[name + e.host] && ((globalThis.__seen ||= {})[name + e.host] = 1))) console.log(`  [${name}] ${JSON.stringify(e).slice(0, 180)}`); } });
    people[name] = c;
    return c.start();
  }
  const measured = (n) => events.filter((e) => e.event === 'device_measured').length >= n;
  await join('laptop6', 'laptop', 'default'); await sleep(1200);
  await join('phone6', 'phone', 'default'); for (let i = 0; i < 400 && !measured(1); i++) await sleep(250);
  await join('laptop17', 'laptop', KEY); await sleep(1200);
  await join('phone17', 'phone', KEY); for (let i = 0; i < 400 && !measured(2); i++) await sleep(250);
  check(people.laptop6.crew !== people.laptop17.crew && people.laptop17.crew.startsWith('m_'), `two crews, one per model (${people.laptop6.crew || 'net'} / ${people.laptop17.crew})`);
  const readyHost = async (model) => {
    for (let i = 0; i < 720; i++) {
      const h = Object.values(people).find((c) => c.model === model && c.role === 'host' && c.fleet && c.fleet.status === 'ready');
      if (h) return h;
      await sleep(250);
    }
    return null;
  };
  const h6 = await readyHost('default'), h17 = await readyHost(KEY);
  check(h6 && h17 && h6 !== h17, `each crew has its own host and is ready (${h6 && h6.dev}, ${h17 && h17.dev})`);
  await join('visitor6', 'laptop', 'default', false);
  await join('visitor17', 'laptop', KEY, false);
  for (const [who, model] of [['visitor6', 'default'], ['visitor17', KEY]]) {
    let bad = 0;
    for (const [prompt, want] of Object.entries(refs[model]).slice(0, 2)) {
      const got = (await people[who].chat([{ role: 'user', content: prompt }], { maxTokens: 24 })).trim();
      if (got !== want) { bad++; console.log(`  DIFF ${JSON.stringify(got)} vs ${JSON.stringify(want)}`); }
    }
    check(!bad, `${who} asks ${model === 'default' ? 'Qwen3-0.6B' : model}: that model's exact answers`);
  }
  await sleep(1500);
  const list = (await (await fetch('/models')).json()).models;
  console.log('     ', JSON.stringify(list));
  check(list.length === 2 && list.every((m) => m.ready === 1 && m.devices === 2), '/models: both models running, two devices each');
  const c6 = (await (await fetch('/crews')).json()).crews, c17 = (await (await fetch('/crews?model=Qwen3-1.7B')).json()).crews;
  check(c6.length === 1 && c17.length === 1 && c6[0].need_mb <= c17[0].need_mb, `each model's directory sizes crews to its own model (${c6[0] && c6[0].need_mb} MB vs ${c17[0] && c17[0].need_mb} MB)`);
} catch (e) { console.log('FAIL ' + (e.stack || e.message)); fails++; }
for (const c of Object.values(people)) { try { c.stop(); } catch (e) {} }
kill();
console.log(fails ? `${fails} FAILED` : 'MODELS: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 300);
