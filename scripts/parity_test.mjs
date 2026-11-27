// Helpers, probation, remembered tests in the page host (11-27, docs/PARITY.md).
//   node scripts/parity_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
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
// browser storage stand-ins: the Cache API (saved layer pieces) and a storage estimate
const cacheStore = new Map();
const keyOf = (k) => new URL(typeof k === 'string' ? k : k.url, 'https://local/').href;
globalThis.caches = { open: async (name) => {
  if (!cacheStore.has(name)) cacheStore.set(name, new Map());
  const m = cacheStore.get(name);
  return { match: async (k) => (m.has(keyOf(k)) ? new Response(m.get(keyOf(k)).slice(0)) : undefined),
           put: async (k, r) => { m.set(keyOf(k), await r.arrayBuffer()); },
           delete: async (k) => m.delete(keyOf(k)),
           keys: async () => [...m.keys()].map((url) => ({ url })) };
} };
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0, storage: { estimate: async () => ({ quota: 4e9, usage: 0 }) } }, configurable: true }); } catch (e) {}
const dir = mkdtempSync(tmpdir() + '/pf-');
writeFileSync(`${dir}/shader.mjs`, await (await realFetch(ORIGIN + '/shader.js')).text());
const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
const { loadEdges, linkPair, CHAIN_FRAME_BYTES } = await import(ROOT + 'mesh/static/pagehost.mjs');
CHAIN_FRAME_BYTES.max = 8 * 1024 * 2;     // 8 rows a message: every prompt goes down the chain in pieces
const { PageFleet } = await import(ROOT + 'mesh/static/pagefleet.mjs');
const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());
const model = await (await realFetch(ORIGIN + '/host/model')).json();
const edges = await loadEdges('', fetch);
const events = [];
const mb = Math.floor(12 * model.layer_bytes / 1e6) + 1;     // each device holds 12 layers
const budgets = Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb]));
const fleet = new PageFleet({ model, edges, budgets, hostMax: 4, workers: 3, settleMs: 800, spikeMaxMb: 400,
  upgrade: { gain: 0.15, holdMs: 1e9, everyMs: 1e9 }, check: { firstMs: 1e9, everyMs: 1e9 },
  makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }),
  log: (e) => { events.push(e); if (['plan', 'chat_ready', 'worker_lost', 'seeded', 'seed_failed', 'probation', 'worker_hello'].includes(e.event)) console.log('  ' + JSON.stringify(e).slice(0, 220)); } });
const links = {};
const join = async (name) => {
  const [hostEnd, devEnd] = linkPair(5);
  page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd, onStatus: () => {} });
  links[name] = hostEnd;
  await fleet.add(hostEnd, name);
};
for (const name of ['dev-a', 'dev-b', 'dev-c']) await join(name);
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const until = async (f, ms = 120000) => { const end = Date.now() + ms; while (Date.now() < end) { if (f()) return true; await new Promise((r) => setTimeout(r, 250)); } return false; };
const ask = async () => {
  let bad = 0;
  for (const [prompt, want] of Object.entries(ref)) {
    const { ids: out } = await fleet.generate(tok.encode(tokMod.chatPrompt([{ role: 'user', content: prompt }])), 24);
    const dec = tok.decoder(); if (out.map((i) => dec(i)).join('').trim() !== want) bad++;
  }
  return bad;
};
await fleet.ready();
check((await ask()) === 0, 'crew answers exactly');
const helper = [...fleet.devices.values()].find((d) => !fleet.stages.includes(d.stage)).name;
check(await until(() => events.some((e) => e.event === 'seeded' && e.name === helper && e.layers.length)), `the helper (${helper}) keeps layer pieces for others`);
// a device carrying layers drops and comes straight back: probation
const carrier = [...fleet.devices.values()].filter((d) => fleet.stages.includes(d.stage) && d.name !== helper).sort((a, b) => a.loaded[0] - b.loaded[0])[0].name;
links[carrier].close();
await until(() => !fleet.devices.has(carrier));
await join(carrier);
check(events.some((e) => e.event === 'probation' && e.name === carrier), `${carrier} dropped while carrying layers: on probation when it comes back`);
const remembered = events.filter((e) => e.event === 'device_measured' && e.name === carrier).pop();
check(remembered && remembered.remembered_mb > 0, `its memory test was capped at what it already proved (${remembered && remembered.remembered_mb} MB)`);
await fleet.ready();
await until(() => fleet.coordinator && fleet.status === 'ready');
const using = [...fleet.devices.values()].filter((d) => fleet.stages.includes(d.stage)).map((d) => d.name);
console.log('      now carrying:', using.join(', '));
check(!using.includes(carrier), 'the crew re-planned without it (the others can hold the model)');
const hello = events.filter((e) => e.event === 'worker_hello' && e.name === helper).pop();
console.log('      the helper loaded its layers from:', JSON.stringify(hello && hello.source));
check((await ask()) === 0, 'still answers exactly');
console.log(fails ? `${fails} FAILED` : 'PARITY (helpers, probation, remembered tests): ALL PASS');
fleet.close();
process.exit(fails ? 1 : 0);
