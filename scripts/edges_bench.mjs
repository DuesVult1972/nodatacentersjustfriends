// The page host's output layer: graphics chip vs plain JS. Same word for random hidden
// states (the same numbers, summed in a different order), and the time per word.
//   node scripts/edges_bench.mjs shards/<model>.edges.json shards/<model>.edges.bin [n]
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const [META, BLOB, N = '20'] = process.argv.slice(2);
const ROOT = new URL('..', import.meta.url).pathname;
const require = createRequire(ROOT + 'scripts/package.json');
const { create, globals } = require('webgpu');
Object.assign(globalThis, globals);
const adapter = await create([]).requestAdapter();
const device = await adapter.requestDevice({ requiredLimits: {
  maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
const { makeEdges, makeGpuEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
const meta = JSON.parse(readFileSync(META, 'utf8'));
const buf = readFileSync(BLOB);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const u16 = ([o, n]) => new Uint16Array(ab, o, n / 2);
const parts = { ...meta, embed: u16(meta.embed), head: meta.head ? u16(meta.head) : u16(meta.embed),
                norm: new Float32Array(ab.slice(meta.norm[0], meta.norm[0] + meta.norm[1])) };
const cpu = makeEdges(parts);
let t = performance.now();
const gpu = await makeGpuEdges(device, parts);
console.log(`${meta.model}: output layer ${meta.vocab} x ${meta.hidden} on the GPU in ${((performance.now() - t) / 1000).toFixed(1)} s (bind limit ${(device.limits.maxStorageBufferBindingSize / 2 ** 20) | 0} MB)`);
let same = 0, tc = 0, tg = 0;
for (let k = 0; k < +N; k++) {
  // a realistic hidden state: an embedded token, scaled like a late layer's output
  const h = cpu.embed((k * 7919) % meta.vocab).map((v, i) => v * 40 + Math.sin(i * k) * 0.5);
  t = performance.now(); const a = cpu.next(h); tc += performance.now() - t;
  t = performance.now(); const b = await gpu.next(h); tg += performance.now() - t;
  if (a === b) same++; else console.log(`  differ at ${k}: cpu ${a} gpu ${b}`);
}
console.log(`same word ${same}/${N}; per word: plain JS ${(tc / N).toFixed(1)} ms, GPU ${(tg / N).toFixed(1)} ms`);
process.exit(same === +N ? 0 : 1);
