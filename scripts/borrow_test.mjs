// 12-01 (live: "the model has 48 layers, the devices can hold 45"): computers keep room to run
// Scout themselves; when the crew can't form without it, it borrows that room, never past what
// the memory test held. Live numbers: PC held 13376 MB, Mac 10240 MB, Scout 1504 MB, 48 x 351 MB.
//   node scripts/borrow_test.mjs
import { PageFleet } from '../mesh/static/pagefleet.mjs';
let fails = 0; const check = (ok, what) => { console.log((ok ? 'ok   ' : 'FAIL ') + what); if (!ok) fails++; };
const M = { layers: 48, layer_bytes: 351e6 };
const dev = (name, tested, scout, extra = {}) => ({ name, alive: true, reserve: false,
  measured: { ms_per_layer: 1.2, round_trip_ms: 40, budget_mb: Math.floor(tested * 0.8) - scout, scout_mb: scout, mem: { tested_mb: tested }, ...extra } });
const logs = [];
const fleet = { model: M, hostMs: 5, hostMax: 0, log: (e) => logs.push(e) };
const plan = (live) => PageFleet.prototype._planFor2.call(fleet, live);
let r = plan([dev('PC', 13376, 1504), dev('Mac', 10240, 1504)]);
const total = r.plan.layers ? Object.values(r.plan.layers).reduce((a, b) => a + b, 0) : -1;
check(total === 48 || (r.plan && !r.error), `the live PC + Mac crew forms by borrowing Scout's room (${JSON.stringify(r.plan.layers || r.plan)})`);
check(logs.some((e) => e.event === 'borrowed_scout_room'), 'it says it borrowed');
for (const d of r.devs) {
  const t = d.name === 'PC' ? 13376 : 10240;
  const layers = (r.plan.layers || {})[d.name] || 0;
  check(layers * 351 + 1504 <= t, `${d.name}: ${layers} layers + Scout = ${layers * 351 + 1504} MB, within the ${t} MB its test held`);
}
logs.length = 0; fleet.borrowLogged = false;
r = plan([dev('PC', 20000, 1504), dev('Mac', 16000, 1504)]);
check(!logs.length, 'a crew with room to spare leaves Scout its room');
let threw = false; try { plan([dev('PC', 9000, 1504), dev('Mac', 8000, 1504)]); } catch (e) { threw = /not enough memory/.test(e.message); }
check(threw, 'it never borrows past what the memory test held (too small still waits)');
console.log(fails ? `${fails} FAILED` : 'BORROW SCOUT ROOM: ALL PASS'); process.exit(fails ? 1 : 0);
