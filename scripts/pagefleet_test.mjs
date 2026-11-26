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
const { loadEdges, linkPair } = await import(ROOT + 'mesh/static/pagehost.mjs');
const { PageFleet } = await import(ROOT + 'mesh/static/pagefleet.mjs');
const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());
const model = await (await realFetch(ORIGIN + '/host/model')).json();
const edges = await loadEdges('', fetch);
const events = [];
const mb = Math.floor(12 * model.layer_bytes / 1e6) + 1;     // each device holds 12 layers
const budgets = Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb]));
const fleet = new PageFleet({ model, edges, budgets, hostMax: 4, workers: 3, settleMs: 800,
  makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }),
  log: (e) => { events.push(e); if (['plan', 'chat_ready', 'worker_lost', 'answer_restarted', 'plan_waiting'].includes(e.event)) console.log('  ' + JSON.stringify(e)); } });
const links = {};
for (const name of ['dev-a', 'dev-b', 'dev-c']) {
  const [hostEnd, devEnd] = linkPair(5);
  page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd, onStatus: () => {} });
  links[name] = hostEnd;
  fleet.add(hostEnd, name);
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
await fleet.ready();
fails += await ask('3 devices');
// a device drops mid-answer: the answer restarts on the re-planned chain
const ids = tok.encode(tokMod.chatPrompt([{ role: 'user', content: Object.keys(ref)[0] }]));
const p = fleet.generate(ids, 24);
setTimeout(() => links['dev-b'].close(), 1500);
const { ids: out } = await p;
const dec = tok.decoder(); const text = out.map((i) => dec(i)).join('').trim();
const okDrop = text === Object.values(ref)[0];
console.log(`answer with a device dropping mid-way: ${okDrop ? 'finished, same text' : 'DIFF ' + JSON.stringify(text)}`);
if (!okDrop) fails++;
fails += await ask('after the drop (2 devices + host layers)');
console.log(fails ? `${fails} FAILED` : 'PAGE FLEET: ALL PASS');
process.exit(fails ? 1 : 0);
