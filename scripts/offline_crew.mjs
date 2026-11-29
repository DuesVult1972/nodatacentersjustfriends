// The whole 30B offline on this computer's processor, 4 layers at a time (11-28, Butch: "go offline
// and figure this out"): the same engine code and the same files the crew uses (layers built
// from Hugging Face, checked against the saved manifests; edges from Hugging Face), the health
// question, the first word. Saves the last row's numbers after every chunk for comparing with
// the live crew. Memory: edges (~1.3 GB) + one 4-layer chunk at a time; nothing written but
// /tmp/ph-host/offline_rows.json.
//   node scripts/offline_crew.mjs [chunk=4]
import { readFileSync, writeFileSync, mkdtempSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ROOT = new URL('..', import.meta.url).pathname;
const CHUNK = +(process.argv[2] || 4);
const SHARD = 'Qwen3-30B-A3B-2507-AWQ', MODEL = SHARD + '.q4';
globalThis.window = globalThis;
const store = {}; globalThis.localStorage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
const realFetch = globalThis.fetch;
const local = (p) => Promise.resolve(new Response(readFileSync(ROOT + 'meet/public' + p)));
globalThis.fetch = (u, o) => {
  const s = String(u);
  if (s.startsWith('/hub/')) return local(decodeURIComponent(s));
  if (s.startsWith('/shard')) {
    const q = new URL(s, 'http://x').searchParams;
    if (q.get('meta')) return local(`/shardmeta/${SHARD}/${q.get('start')}.json`);
    return Promise.resolve(new Response('no host copy offline', { status: 404 }));
  }
  return realFetch(u, o);
};
const dir = mkdtempSync(tmpdir() + '/offline-');
writeFileSync(`${dir}/shader.mjs`, readFileSync(ROOT + 'meet/public/shader.js'));
const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
const { loadEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
const tok = tokMod.makeTokenizer(JSON.parse(readFileSync(ROOT + 'mesh/static/hostfiles/tokenizer.json', 'utf8')));
const model = JSON.parse(readFileSync(ROOT + 'mesh/static/hostfiles/model.json', 'utf8'));
const t0 = Date.now(), el = () => ((Date.now() - t0) / 1000).toFixed(0) + 's';
console.log('edges from Hugging Face…');
const edges = await loadEdges('', (u) => fetch(u), null, { model: MODEL });
const H = edges.hidden;
const Q = 'What is the capital of France? Answer with one word.';
const PROMPTS = {
  today: tokMod.chatPrompt([{ role: 'user', content: Q }]),
  own_format: `<|im_start|>user\n${Q}<|im_end|>\n<|im_start|>assistant\n`,
  own_plus_start: `<|im_start|>user\n${Q}<|im_end|>\n<|im_start|>assistant\nThe capital of France is`,
};
const names = Object.keys(PROMPTS);
const ID = Object.fromEntries(names.map((k) => [k, tok.encode(PROMPTS[k])]));
console.log(`${el()} edges ok (hidden ${H}); prompts: ${names.map((k) => k + ' ' + ID[k].length).join(', ')}`);
let XS = Object.fromEntries(names.map((k) => { const X = new Float32Array(ID[k].length * H); ID[k].forEach((id, r) => X.set(edges.embed(id), r * H)); return [k, X]; }));
for (let a = 0; a < model.layers; a += CHUNK) {
  const b = Math.min(model.layers, a + CHUNK);
  const E = await page.createCpuEngine(`/shard?start=${a}&end=${b}`, { maxCtx: 64, maxSessions: 4, onStatus: () => {} });
  for (const k of names) {
    if (E.useSession) E.useSession(k);
    const n = ID[k].length, out = new Float32Array(n * H);
    for (let r = 0; r < n; r++) out.set(await E.forward(XS[k].subarray(r * H, (r + 1) * H), r), r * H);
    XS[k] = out;
  }
  console.log(`${el()} layers ${a}-${b} done`);
}
const d = tok.decoder();
for (const k of names) {
  const n = ID[k].length, first = await edges.next(XS[k].subarray((n - 1) * H, n * H));
  console.log(`FIRST WORD [${k}]: id ${first} = ${JSON.stringify(tok.decoder()(first))}${edges.eos.has(first) ? ' (END)' : ''}`);
}
process.exit(0);
