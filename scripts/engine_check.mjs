// Runs the REAL CPU engine (from the host's /shader.js) on a layer range and
// writes its outputs for given input rows, one position at a time.
//   node scripts/engine_check.mjs <host> <start> <end> <in.json> <out.json>
import { readFileSync, writeFileSync, mkdtempSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
const [host, start, end, inFile, outFile] = process.argv.slice(2);
globalThis.window = globalThis;
const mem = {};
globalThis.localStorage = { getItem: (k) => mem[k] ?? null, setItem: (k, v) => { mem[k] = String(v); }, removeItem: (k) => { delete mem[k]; } };
globalThis.sessionStorage = globalThis.localStorage;
const store = new Map();
const cache = { async match(k) { const v = store.get(String(k.url || k)); return v ? new Response(v) : undefined; },
                async put(k, r) { store.set(String(k.url || k), new Uint8Array(await r.arrayBuffer())); },
                async keys() { return []; }, async delete() { return true; } };
globalThis.caches = { open: async () => cache, delete: async () => true };
globalThis.location = { search: '', protocol: 'http:', host: new URL(host).host, href: host + '/worker' };
Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node', maxTouchPoints: 0 }, configurable: true });
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), host), o);
const src = await (await realFetch(host + '/shader.js')).text();
const dir = mkdtempSync(tmpdir() + '/eng-');
const file = `${dir}/shader.mjs`;
writeFileSync(file, src);
const mod = await import(file);
unlinkSync(file);
const engine = await mod.createCpuEngine(`${host}/shard?start=${start}&end=${end}`, {});
const rows = JSON.parse(readFileSync(inFile, 'utf8'));
const out = [];
for (let p = 0; p < rows.length; p++) out.push(Array.from(await engine.forward(Float32Array.from(rows[p]), p)));
writeFileSync(outFile, JSON.stringify(out));
console.log('engine rows', out.length);
process.exit(0);
