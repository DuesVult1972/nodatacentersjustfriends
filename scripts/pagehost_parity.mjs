// Step 2 gate (Decision #184): the page host must give the SAME words as the Python host.
// Runs mesh/static/pagehost.mjs in Node with the page's own CPU engine for the layer slices
// (2 stages, like 2 devices), edges + tokenizer from a running host, and compares the
// answers with the Python host's reference (scripts/simfleet.py reference()).
//
//   node scripts/pagehost_parity.mjs http://127.0.0.1:8795 Qwen3-0.6B 28 /tmp/qm-sim/reference.json
import { readFileSync, writeFileSync, unlinkSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';

const [HOST, MODEL, LAYERS, REF, MODE = 'local', WAN_MS = '0'] = process.argv.slice(2);
// MODE local: the page host runs both slices itself; remote: two simulated devices (the
// real device page code, workerMain) carry them and the page host drives them with the
// frames devices already speak, over a WebSocket-shaped link (+WAN_MS each way)
const ref = JSON.parse(readFileSync(REF, 'utf8')).answers;
const ROOT = new URL('..', import.meta.url).pathname;

// the page code expects a few browser things
globalThis.window = globalThis;
globalThis.location = new URL(HOST + '/worker');
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), HOST), o);
const store = {};
globalThis.localStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };

const dir = mkdtempSync(tmpdir() + '/ph-');
const shaderFile = `${dir}/shader.mjs`;
writeFileSync(shaderFile, await (await realFetch(HOST + '/shader.js')).text());
const page = await import(shaderFile);
unlinkSync(shaderFile);
const { loadEdges, PageCoordinator, localStage, RemoteStage, linkPair } = await import(ROOT + 'mesh/static/pagehost.mjs');
if (!globalThis.navigator || !globalThis.navigator.userAgent) {
  try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0 }, configurable: true }); } catch (e) {}
}
const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
const tok = tokMod.makeTokenizer(await (await realFetch(HOST + '/host/tokenizer.json')).json());

const t0 = Date.now();
const edges = await loadEdges('', fetch);
const half = Math.floor(+LAYERS / 2);
const stages = [];
for (const [i, [a, b]] of [[0, half], [half, +LAYERS]].entries()) {
  if (MODE === 'remote') {
    const [hostEnd, devEnd] = linkPair(+WAN_MS);
    page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd, onStatus: () => {} });
    const st = new RemoteStage(hostEnd, `device-${i + 1}`);
    await st.load(MODEL, a, b);
    stages.push(st);
  } else {
    const eng = await page.createCpuEngine(`/shard?model=${encodeURIComponent(MODEL)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 });
    stages.push(localStage(eng));
  }
}
console.log(`${MODE}: loaded edges + 2 stages in ${((Date.now() - t0) / 1000).toFixed(1)} s`);

const co = new PageCoordinator(edges, stages);
let fail = 0;
for (const [prompt, want] of Object.entries(ref)) {
  const ids = tok.encode(tokMod.chatPrompt([{ role: 'user', content: prompt }]));
  const t = Date.now();
  const { ids: out } = await co.generateIds(ids, 24);
  const dec = tok.decoder();
  const text = out.map((i) => dec(i)).join('').trim();
  const ok = text === want;
  if (!ok) fail++;
  console.log(`${ok ? 'SAME' : 'DIFF'} ${((Date.now() - t) / 1000).toFixed(1)} s  ${JSON.stringify(text)}${ok ? '' : `\n     python: ${JSON.stringify(want)}`}`);
}
console.log(fail ? `${fail} DIFFERENT` : 'ALL SAME AS THE PYTHON HOST');
process.exit(fail ? 1 : 0);
