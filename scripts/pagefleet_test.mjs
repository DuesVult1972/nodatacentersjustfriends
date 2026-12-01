// Step 2 (Decision #184): the page host manages devices itself. Three simulated device
// pages (the real page code) link to a page host; it measures them, plans with the page
// planner, loads them, and answers like the Python host. Then one device drops: the pool
// re-plans on the two left (+ the host's own layers) and still answers the same; an answer
// that loses a device mid-way starts over on the new chain.
//   node scripts/pagefleet_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
import { readFileSync, writeFileSync, unlinkSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
const [ORIGIN, REF] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(REF, 'utf8')).answers;
const ROOT = new URL('..', import.meta.url).pathname;
// real WebRTC between the simulated devices (chain mode links device to device)
const { createRequire } = await import('node:module');
const { RTCPeerConnection } = await import(createRequire(ROOT + 'scripts/package.json').resolve('node-datachannel/polyfill'));
globalThis.RTCPeerConnection = RTCPeerConnection;
globalThis.window = globalThis;
globalThis.location = new URL(ORIGIN + '/worker');
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), ORIGIN), o);
const store = {};
globalThis.localStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0 }, configurable: true }); } catch (e) {}
const dir = mkdtempSync(tmpdir() + '/pf-');
writeFileSync(`${dir}/shader.mjs`, await (await realFetch(ORIGIN + '/shader.js')).text());
const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
const { loadEdges, linkPair, CHAIN_FRAME_BYTES, REMOTE_FRAME_BYTES } = await import(ROOT + 'mesh/static/pagehost.mjs');
CHAIN_FRAME_BYTES.max = 8 * 1024 * 2;     // 8 rows a message: every prompt goes down the chain in pieces
REMOTE_FRAME_BYTES.max = 8 * 1024 * 2;    // and through the host the same way (11-28: a big frame failed live)
// a link that refuses big messages, like a real WebRTC channel (~256 KB): here anything over 8 rows
const FRAME_CAP = 8 * 1024 * 2 + 4096;
const { PageFleet } = await import(ROOT + 'mesh/static/pagefleet.mjs');
const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());
const model = await (await realFetch(ORIGIN + '/host/model')).json();
const edges = await loadEdges('', fetch);
const events = [];
const mb = Math.floor(12 * model.layer_bytes / 1e6) + 1;     // each device holds 12 layers
const budgets = Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb]));
const fleet = new PageFleet({ model, edges, budgets, hostMax: 4, workers: 3, settleMs: 800, spikeMaxMb: 400,
  upgrade: { gain: 0.15, holdMs: 3000, everyMs: 0 },
  // test only: the late devices are measured as a fast big one and a barely better one
  measureOverride: (name, m) => name === 'dev-fast' ? { ms_per_layer: m.ms_per_layer / 4, budget_mb: 30 * model.layer_bytes / 1e6 }
                             : name === 'dev-meh' ? { round_trip_ms: m.round_trip_ms }
                             // 12-01: claims to be fast, but its link is slow: the estimate says upgrade, timing says no
                             : name === 'dev-liar' ? { ms_per_layer: m.ms_per_layer / 8, budget_mb: 40 * model.layer_bytes / 1e6, round_trip_ms: 1 } : null,
  makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }),
  log: (e) => { events.push(e); if (['device_measured', 'probe_failed', 'plan', 'chat_ready', 'worker_lost', 'answer_restarted', 'answer_continued', 'plan_waiting', 'upgrade_check', 'upgrade_start', 'upgraded', 'upgrade_failed', 'chain_on', 'chain_off', 'health_ok', 'health_failed'].includes(e.event)) console.log('  ' + JSON.stringify(e)); } });
const links = {};
for (const name of ['dev-a', 'dev-b', 'dev-c']) {
  const [hostEnd, devEnd] = linkPair(5);
  for (const end of [hostEnd, devEnd]) {   // refuse big messages, like a real WebRTC channel
    const send = end.send;
    end.send = (d) => { if (d && d.byteLength > FRAME_CAP) throw new Error(`message of ${d.byteLength} bytes is larger than the max message size`); return send(d); };
  }
  page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd, onStatus: () => {} });
  links[name] = hostEnd;
  await fleet.add(hostEnd, name);   // one at a time: the simulated pages share one localStorage
}
async function ask(label) {
  let fail = 0;
  for (const [prompt, want] of Object.entries(ref)) {
    const ids = tok.encode(tokMod.chatPrompt([{ role: 'user', content: prompt }]));
    const { ids: out } = await fleet.generate(ids, 24);
    const dec = tok.decoder(); const text = out.map((i) => dec(i)).join('').trim();
    if (text !== want) { fail++; console.log(`  DIFF ${JSON.stringify(text)} vs ${JSON.stringify(want)}`); }
  }
  console.log(`${label}: ${fail ? fail + ' DIFFERENT' : 'all 3 same as the Python host'}`);
  return fail;
}
let fails = 0;
// 11-28: the crew answers a known question before it's ready. A wrong answer: no questions, no
// workaround (Butch: order shouldn't matter); ready once it's right
let healthCalls = 0;
fleet.health = { ids: tok.encode(tokMod.chatPrompt([{ role: 'user', content: 'What is the capital of France? Answer with one word.' }])),
  text: (toks) => { const d = tok.decoder(); return toks.map((t) => d(t)).join(''); },
  check: (t) => ++healthCalls > 1 && t.trim().length > 0 };
for (let i = 0; i < 600 && !events.some((e) => e.event === 'health_failed'); i++) await new Promise((r) => setTimeout(r, 100));
const notReady = !fleet.coordinator && /can’t answer/.test(fleet.status);
console.log(`${notReady ? 'ok  ' : 'FAIL'} a crew whose check answer is wrong takes no questions (${fleet.status})`); if (!notReady) fails++;
fleet._schedule(); await fleet.ready();
{
  const ho = events.filter((e) => e.event === 'health_ok');
  console.log(`${ho.length ? 'ok  ' : 'FAIL'} after a change it checks again and is ready (said: ${JSON.stringify(ho[0] && ho[0].said)})`); if (!ho.length) fails++;
}
fails += await ask('3 devices');
// 11-28: the way through the host (when devices can't link to each other), with every message capped
fleet.chain = false; fleet.coordinator = null; fleet._schedule(); await fleet.ready();
fails += await ask('through the host, messages capped (prompts in pieces)');
fleet.chain = true; fleet.coordinator = null; fleet._schedule(); await fleet.ready();
// chain mode (11-27): the answers above went device to device, never fell back
const chainOn = events.some((e) => e.event === 'chain_on'), chainOff = events.filter((e) => e.event === 'chain_off');
console.log(`chain mode: ${chainOn && !chainOff.length ? 'used, no fallback' : 'NOT USED' + (chainOff.length ? ' (' + chainOff[0].why + ')' : '')}`);
if (!chainOn || chainOff.length) fails++;
// a device drops mid-answer (after 6 words): the re-planned chain carries on from those words
// (11-29: it used to start the answer over), and the text is still exactly the reference
const ids = tok.encode(tokMod.chatPrompt([{ role: 'user', content: Object.keys(ref)[0] }]));
let seen = 0, restarted = false;
const p = fleet.generate(ids, 24, { onToken: () => { if (++seen === 6) links['dev-b'].close(); }, onRestart: () => { restarted = true; } });
const { ids: out } = await p;
const dec = tok.decoder(); const text = out.map((i) => dec(i)).join('').trim();
const cont = events.filter((e) => e.event === 'answer_continued').pop();
const okDrop = text === Object.values(ref)[0] && !restarted && cont && cont.words_kept >= 6;
console.log(`answer with a device dropping mid-way: ${okDrop ? `carried on after ${cont.words_kept} words, same text, no restart` : 'DIFF ' + JSON.stringify({ text, restarted, cont })}`);
if (!okDrop) fails++;
fails += await ask('after the drop (2 devices + host layers)');
// a fast device joins the working pool: used, after the hold, between answers
function join(name) {
  const [hostEnd, devEnd] = linkPair(5);
  page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd, onStatus: () => {} });
  links[name] = hostEnd; return fleet.add(hostEnd, name);
}
await join('dev-fast');
for (let i = 0; i < 120 && !events.some((e) => e.event === 'upgraded'); i++) await fleet.generate(ids, 4).then(() => new Promise((r) => setTimeout(r, 200)));
const up = events.find((e) => e.event === 'upgraded');
console.log(up ? `fast device used: ${JSON.stringify(fleet.current.layers)}` : 'NO UPGRADE');
if (!up) fails++;
fails += await ask('after the upgrade');
// a barely better device joins: no change (no re-planning churn)
const before = JSON.stringify(fleet.current.layers);
await join('dev-meh');
await new Promise((r) => setTimeout(r, 6000));
const churn = JSON.stringify(fleet.current.layers) !== before || events.filter((e) => e.event === 'upgraded').length > 1;
console.log(churn ? 'CHURN: re-planned for a small gain' : 'barely-better device: no re-plan (kept the chain)');
if (churn) fails++;
// 12-01 (Butch: plans "need to be tested", not estimated): a device whose numbers promise a faster
// chain but whose link is slow: the crew switches, times the new chain on real words, finds it
// slower and switches back (and doesn't try that plan again)
{
  fleet.health.speedIds = tok.encode(tokMod.chatPrompt([{ role: 'user', content: 'Count from 1 to 40, separated by commas.' }]));
  fleet.measureWords = 8;
  const keep = JSON.stringify(fleet.current.layers);
  const [hostEnd, devEnd] = linkPair(120);
  page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd, onStatus: () => {} });
  links['dev-liar'] = hostEnd; await fleet.add(hostEnd, 'dev-liar');
  for (let i = 0; i < 400 && !events.some((e) => e.event === 'upgrade_reverted'); i++) await new Promise((r) => setTimeout(r, 250));
  for (let i = 0; i < 400 && fleet.status !== 'ready'; i++) await new Promise((r) => setTimeout(r, 250));
  const rv = events.find((e) => e.event === 'upgrade_reverted');
  const back = JSON.stringify(fleet.current.layers) === keep;
  const ok = rv && back && rv.measured_ms > rv.was_measured_ms;
  console.log(ok ? `estimate said faster, timing said slower (${rv.was_measured_ms} -> ${rv.measured_ms} ms a word): switched back` : 'NO SWITCH BACK ' + JSON.stringify({ rv, back, now: fleet.current.layers }));
  if (!ok) fails++;
  fails += await ask('after switching back');
}
console.log(fails ? `${fails} FAILED` : 'PAGE FLEET: ALL PASS');
fleet.close();
process.exit(fails ? 1 : 0);
