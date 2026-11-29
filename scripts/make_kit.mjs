// The compact kit for asking privately, built once and served from the site (11-29, Butch: a
// visitor's first question took ~1.75 min: the asker downloaded the full 1.2 GB first/last step).
// The same kit phones build from Hugging Face (4-bit output layer + exact rows of the 20,000
// most common words + their input rows, ~340 MB), cut into pieces under 25 MiB with a SHA-256
// per file; pages fetch it from the site and check every byte.
//   node scripts/make_kit.mjs [model=Qwen3-30B-A3B-2507-AWQ.q4] [out=kit_files]
import { readFileSync, writeFileSync, mkdirSync, rmSync } from 'node:fs';
import { createHash } from 'node:crypto';
const ROOT = new URL('..', import.meta.url).pathname;
const MODEL = process.argv[2] || 'Qwen3-30B-A3B-2507-AWQ.q4';
const OUT = ROOT + (process.argv[3] || 'kit_files') + '/' + MODEL;
const PART = 24 * 1024 * 1024;
const { hubPhoneKit } = await import(ROOT + 'mesh/static/pagehost.mjs');
const local = (u) => Promise.resolve(new Response(readFileSync(ROOT + 'meet/public' + decodeURIComponent(String(u)))));
const t0 = Date.now();
let last = 0;
const kit = await hubPhoneKit(MODEL, { fetchFn: local, fullEmbed: true, onProgress: (g, t) => { const p = Math.floor(100 * g / t); if (p >= last + 10) { last = p; console.log(`  ${p}%`); } } });
rmSync(OUT, { recursive: true, force: true }); mkdirSync(OUT, { recursive: true });
const files = {};
const save = (name, arr) => {
  const b = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let parts = 0;
  for (let i = 0; i < b.length; i += PART) writeFileSync(`${OUT}/${name}.${String(parts++).padStart(2, '0')}.bin`, b.subarray(i, i + PART));
  files[name] = { bytes: b.length, parts, sha256: createHash('sha256').update(b).digest('hex') };
};
save('q', kit.head.q); save('scale', kit.head.scale); save('keep', kit.head.keep); save('norm', kit.norm);
if (kit.embedKeep) save('embed', kit.embedKeep);
if (kit.embed4) { save('embed_q', kit.embed4.q); save('embed_scale', kit.embed4.scale); }
writeFileSync(`${OUT}/meta.json`, JSON.stringify({ vocab: kit.head.vocab, H: kit.head.H, common: kit.head.common, tied: !kit.embedKeep,
  eps: kit.eps, eos: kit.eos, model: kit.model, files }));
console.log(`kit in ${OUT}: ${Object.entries(files).map(([k, v]) => `${k} ${(v.bytes / 1e6).toFixed(0)} MB`).join(', ')} (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
process.exit(0);
