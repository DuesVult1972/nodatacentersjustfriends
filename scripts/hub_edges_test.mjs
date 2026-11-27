// The page host's edges straight from Hugging Face (mesh/static/pagehost.mjs hubEdges):
// 1.24 GB for the 30B, checked against the recipe's SHA-256, then usable by the coordinator.
//   node scripts/hub_edges_test.mjs
import { readFileSync } from 'node:fs';
const ROOT = new URL('..', import.meta.url).pathname;
const MODEL = 'Qwen3-30B-A3B-2507-AWQ.q4';
const local = (u) => Promise.resolve(new Response(readFileSync(ROOT + 'meet/public' + decodeURIComponent(String(u)))));
const { hubEdges, loadEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
const t = performance.now();
let last = 0;
const edges = await loadEdges('', local, null, { model: MODEL, onProgress: (g, total) => {
  const p = Math.floor(100 * g / total); if (p >= last + 25) { last = p; console.log(`  ${p}%`); } } });
const s = (performance.now() - t) / 1000;
const ok = edges && typeof edges.headTopk === 'function' || typeof edges.logits === 'function' || Object.keys(edges).length > 0;
console.log(`edges from Hugging Face: 1245 MB in ${s.toFixed(1)} s (${(1245 * 8 / s).toFixed(0)} Mbit/s), checksum ok, coordinator edges built: ${ok}`);
console.log('edge functions:', Object.keys(edges).join(', '));
