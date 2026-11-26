// The device code's Hugging Face path (mesh/webbk.py hubStream) builds real layers from the
// public files; each must have the host's SHA-256 (shards/<model>.q4.<L>-<L+1>.json).
//   node scripts/hub_test.mjs 5 13      (layers; downloads ~322 MB each from Hugging Face)
import { readFileSync, writeFileSync, mkdtempSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
const ROOT = new URL('..', import.meta.url).pathname;
const MODEL = 'Qwen3-30B-A3B-2507-AWQ.q4';
globalThis.window = globalThis;
const store = {}; globalThis.localStorage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => String(u).startsWith('/hub/')
  ? Promise.resolve(new Response(readFileSync(ROOT + 'meet/public' + decodeURIComponent(String(u)))))
  : realFetch(u, o);
const dir = mkdtempSync(tmpdir() + '/hub-');
writeFileSync(`${dir}/shader.mjs`, readFileSync(ROOT + 'meet/public/shader.js'));
const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
let fails = 0;
for (const L of process.argv.slice(2).map(Number)) {
  const man = JSON.parse(readFileSync(`${ROOT}shards/${MODEL}.${L}-${L + 1}.json`, 'utf8'));
  const t = performance.now();
  const stream = await page.hubStream(man);
  const h = createHash('sha256'); let n = 0;
  for await (const chunk of stream) { h.update(chunk); n += chunk.byteLength; }
  const s = (performance.now() - t) / 1000, sha = h.digest('hex');
  const ok = sha === man.sha256 && n === man.bytes;
  if (!ok) fails++;
  console.log(`layer ${L}: ${(n / 1e6).toFixed(0)} MB built in ${s.toFixed(1)} s (${(322e6 * 8 / 1e6 / s).toFixed(0)} Mbit/s from Hugging Face) - ${ok ? 'SAME SHA-256 AS THE HOST' : 'DIFFERENT'}`);
}
console.log(fails ? `${fails} FAILED` : 'HUB: ALL PASS');
process.exit(fails ? 1 : 0);
