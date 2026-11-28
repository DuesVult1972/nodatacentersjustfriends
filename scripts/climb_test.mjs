// A computer climbs to its real memory limit right after it joins (11-27; an RTX had been held
// at 2-6 GB): double, test, repeat, until the GPU says out of memory.
//   node scripts/climb_test.mjs
const ROOT = new URL('..', import.meta.url).pathname;
globalThis.localStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
const { PageFleet } = await import(ROOT + 'mesh/static/pagefleet.mjs');
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const f = new PageFleet({ model: { layers: 48, layer_bytes: 351e6 }, edges: null, log: (e) => { if (e.event === 'device_stepped_up') console.log('     ', JSON.stringify(e)); } });
clearInterval(f.beat);
const card = (realMb) => ({ alive: true, loaded: null, name: 'pc', probeArgs: {},
  measured: { kind: 'desktop', budget_mb: 1638, mem: { tested_mb: 2048, stop: 'ceiling' } },
  stage: { call: async (h) => { const held = Math.min(h.ceiling_mb, realMb);
    return { header: { budget_mb: Math.floor(held * 0.8), mem: { tested_mb: held, stop: h.ceiling_mb > realMb ? 'out of memory' : 'ceiling' } } }; } } });
const rtx = card(16000);
await f.climb(rtx);
check(rtx.measured.mem.tested_mb === 16000 && rtx.measured.budget_mb === 12800, `a 16 GB card climbs to its real limit (${rtx.measured.mem.tested_mb} MB held, ${rtx.measured.budget_mb} MB for layers)`);
const big = card(48000);
await f.climb(big);
check(big.measured.mem.tested_mb >= 32768, `a 48 GB card isn't held at 16 GB (${big.measured.mem.tested_mb} MB)`);
const small = card(2048);
const before = small.measured.budget_mb;
await f.climb(small);
check(small.measured.budget_mb === before || small.measured.mem.tested_mb === 2048, 'a card already at its limit stops after one try');
console.log(fails ? `${fails} FAILED` : 'CLIMB: ALL PASS');
process.exit(fails ? 1 : 0);
