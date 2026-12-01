// The compact asking kit loads from the site's copy, every file checked, and picks words
// (11-29). Reads meet/public/kit (run scripts/make_kit.mjs + export first); rare rows come from
// Hugging Face, so this needs the internet.
import { readFileSync } from 'node:fs';
const ROOT = new URL('..', import.meta.url).pathname;
const MODEL = 'Qwen3-30B-A3B-2507-AWQ.q4';
const { sitePhoneKit, savedPhoneKit, makePhoneEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const local = (u) => { try { return Promise.resolve(new Response(readFileSync(ROOT + 'meet/public' + decodeURIComponent(String(u))))); } catch (e) { return Promise.resolve(new Response('', { status: 404 })); } };
const t0 = Date.now();
const kit = await sitePhoneKit(MODEL, { fetchFn: local });
check(kit && kit.head.q.length === kit.head.vocab * kit.head.H / 2, `the kit loads from the site's copy with every checksum ok (${((Date.now() - t0) / 1000).toFixed(1)} s, vocab ${kit && kit.head.vocab})`);
const edges = makePhoneEdges(kit);
const h = await edges.embed(12095);          // " Paris": a common word's input row
check(h.length === kit.head.H && h.some((x) => x !== 0), 'it gives a word its input numbers');
const next = await edges.next(h);
check(Number.isInteger(next) && next >= 0 && next < kit.head.vocab, `it picks a next word (${next})`);
// Hugging Face refuses the rare-word lookups (live 11-29: HTTP 429): the answer goes on with the 4-bit score
const refusing = makePhoneEdges({ ...kit, readRows: () => Promise.reject(new Error('Hugging Face: HTTP 429')) });
refusing.stats.maxErr = 1e9;                  // every finalist counts as worth looking up
const hr = new Float32Array(kit.head.H); for (let i = 0; i < hr.length; i++) hr[i] = Math.sin(i * 1.7) * 3;
const w = await refusing.next(hr).then((x) => x, (e) => 'threw: ' + e.message);
check(Number.isInteger(w) && refusing.stats.approx > 0, `refused lookups don't end the answer (picked ${w}, ${refusing.stats.approx} words scored with the 4-bit copy)`);
const t1 = Date.now(); await refusing.next(hr);
check(Date.now() - t1 < 1500, `after a refusal, lookups pause: the next word doesn't wait (${Date.now() - t1} ms)`);
// 12-01 (live, iPad: a Deep Brief failed with "lookups paused: Hugging Face refused"): a rare word
// in the QUESTION whose lookup is refused uses the 4-bit row too, so the answer still goes on
const refuseAll = () => Promise.reject(new Error('Hugging Face: HTTP 429'));
const phoneNoNet = makePhoneEdges({ ...kit, readRows: refuseAll, readEmbedRows: refuseAll });
const r1 = await phoneNoNet.embed(150000).then((v) => v, (e) => 'threw: ' + e.message);
const r2 = await phoneNoNet.embed(150001).then((v) => v, (e) => 'threw: ' + e.message);   // while lookups are paused
check(r1 instanceof Float32Array && r2 instanceof Float32Array && phoneNoNet.stats.approxIn === 2,
  `a rare question word whose lookup is refused (and the next, while paused) gets its 4-bit row (${typeof r1 === 'string' ? r1 : 'ok'}, ${typeof r2 === 'string' ? r2 : 'ok'})`);
// 12-01 (live, iPad): a kit saved before the 4-bit input rows were kept, then Hugging Face says 429
// to everything: loading the saved kit fetches those rows once, and a rare question word still works
{
  const store = new Map();
  globalThis.caches = { open: async () => ({ match: async (k) => store.has(k) ? new Response(store.get(k)) : undefined,
                                             put: async (k, r) => { store.set(k, await r.arrayBuffer()); } }) };
  const first = await savedPhoneKit(MODEL, { fetchFn: local });          // builds and saves it
  const savedNow = [...store.keys()].some((k) => k.endsWith('/embed_q'));
  for (const k of [...store.keys()]) if (/embed_(q|scale)$/.test(k)) store.delete(k);   // as saved by the old code
  const again = await savedPhoneKit(MODEL, { fetchFn: local });
  const e2 = makePhoneEdges({ ...again, readRows: refuseAll, readEmbedRows: refuseAll });
  const rr = await e2.embed(150002).then((v) => v, (e) => 'threw: ' + e.message);
  check(first.embed4 && savedNow && again.embed4 && rr instanceof Float32Array && [...store.keys()].some((k) => k.endsWith('/embed_q')),
    `a saved kit keeps its 4-bit input rows (an old saved copy gets them once), so a rare question word works with Hugging Face refusing (${typeof rr === 'string' ? rr : 'ok'})`);
  delete globalThis.caches;
}
// a computer's first questions: no lookups at all, rare words' inputs from the 4-bit table
const noNet = () => Promise.reject(new Error('no lookups allowed'));
const quiet = makePhoneEdges({ ...kit, readRows: noNet, readEmbedRows: noNet, lookups: false });
const rareIn = await quiet.embed(150000).then((v) => v, (e) => 'threw: ' + e.message);
check(kit.embed4 && rareIn instanceof Float32Array && rareIn.some((x) => x !== 0), 'a rare word gets its input numbers with no lookup (4-bit table)');
const commonIn = await quiet.embed(12095);
check(commonIn.length === kit.head.H, 'common words stay exact');
const w2 = await quiet.next(hr).then((x) => x, (e) => 'threw: ' + e.message);
check(Number.isInteger(w2), `it picks words with no lookups (${w2})`);
// a broken piece is refused
const bad = (u) => String(u).includes('scale.00') ? Promise.resolve(new Response(new Uint8Array(10))) : local(u);
const err = await sitePhoneKit(MODEL, { fetchFn: bad }).then(() => null, (e) => e.message);
check(/short|checksum/.test(err || ''), `a damaged piece is refused (${err})`);
console.log(fails ? `${fails} FAILED` : 'COMPACT KIT: ALL PASS');
process.exit(fails ? 1 : 0);
