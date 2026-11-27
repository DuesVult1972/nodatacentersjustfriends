// Phones and tablets keep at most ~400 MB of model data (11-27: Butch's iPad held 671 MB).
//   node scripts/storage_cap_test.mjs        (after scripts/export_page.py)
import { readFileSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ROOT = new URL('..', import.meta.url).pathname;
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const store = {};
globalThis.localStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
globalThis.window = globalThis;
globalThis.location = new URL('https://example.test/');
const entries = new Map();     // path -> bytes
const nav = { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)', maxTouchPoints: 5,
  storage: { estimate: async () => ({ usage: [...entries.values()].reduce((a, b) => a + b, 0), quota: 5e9 }) } };
Object.defineProperty(globalThis, 'navigator', { value: nav, configurable: true });
globalThis.caches = { open: async () => ({
  keys: async () => [...entries.keys()].map((p) => ({ url: 'https://example.test' + p })),
  delete: async (r) => entries.delete(new URL(r.url).pathname) }) };
const dir = mkdtempSync(tmpdir() + '/cap-');
writeFileSync(`${dir}/shader.mjs`, readFileSync(ROOT + 'meet/public/shader.js', 'utf8'));
const page = await import(`${dir}/shader.mjs`);
const used = {};
for (let i = 0; i < 5; i++) { const p = `/shard-cache/m/${i}-${i + 1}/x`; entries.set(p, 100e6); used[p] = 1000 + i; }
store.qm_used = JSON.stringify(used);
const said = [];
await page.capSaved((t) => said.push(t));
check([...entries.values()].reduce((a, b) => a + b, 0) <= 400e6, `a phone keeps ≤ 400 MB (${entries.size} pieces left)`);
check(!entries.has('/shard-cache/m/0-1/x') && entries.has('/shard-cache/m/4-5/x'), 'the least recently used piece goes first');
check(said.length === 1, `it says so: "${said[0]}"`);
nav.userAgent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'; nav.maxTouchPoints = 0;
for (let i = 5; i < 12; i++) entries.set(`/shard-cache/m/${i}/x`, 100e6);
const before = entries.size;
await page.capSaved(() => {});
check(entries.size === before, 'a desktop is not capped (it holds real layers)');
console.log(fails ? `${fails} FAILED` : 'STORAGE CAP: ALL PASS');
process.exit(fails ? 1 : 0);
