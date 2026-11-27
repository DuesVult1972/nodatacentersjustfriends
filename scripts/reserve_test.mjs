// The host's own device is a reserve (11-27, Butch: "with more devices a device could soley be
// host and not need to feed layers"): planned only while the others can't hold the model.
//   node scripts/reserve_test.mjs
const ROOT = new URL('..', import.meta.url).pathname;
const { PageFleet } = await import(ROOT + 'mesh/static/pagefleet.mjs');
const M = { layers: 48, layer_bytes: 330e6 };
const f = new PageFleet({ model: M, edges: null });
f.close();
const dev = (name, layers, ms, reserve = false) => ({ name, reserve, alive: true,
  measured: { ms_per_layer: ms, budget_mb: layers * 330 + 1, round_trip_ms: 20 } });
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const uses = (r, n) => (r.plan.layers[n] || 0) > 0;

let r = f._planFor([dev('host', 48, 2, true)]);
check(uses(r, 'host'), 'host alone: it carries the model');
r = f._planFor([dev('host', 30, 2, true), dev('M4', 20, 4)]);
check(uses(r, 'host') && uses(r, 'M4') && !r.freesReserve, 'others too small (20 of 48): host carries the rest');
r = f._planFor([dev('host', 48, 2, true), dev('M4', 20, 4), dev('RTX', 47, 3)]);
check(!uses(r, 'host') && r.freesReserve, 'others hold all 48: host carries none, only coordinates');
// a working crew on the host + M4; the RTX joins -> freeing the host is worth a change
f.devices = new Map([['host', { ...dev('host', 30, 2, true), stage: 'S1' }], ['M4', { ...dev('M4', 20, 4), stage: 'S2' }]]);
f.stages = ['S1', 'S2'];
f.current = { msPerToken: f._planFor([...f.devices.values()]).plan.ms_per_token };
check(f.usesReserve(), 'the running crew uses the host');
const rtx = { ...dev('RTX', 47, 3), stage: 'S3', since: Date.now() };
f.devices.set('RTX', rtx);
const logs = []; f.log = (e) => logs.push(e);
f._watchUpgrade(rtx);
const c = logs.find((e) => e.event === 'upgrade_check');
check(c && c.uses && c.gain >= f.upgrade.gain, `RTX joins: a change to free the host is scheduled (gain ${c && c.gain})`);
clearTimeout(rtx.upgradeTimer);
console.log(fails ? `${fails} FAILED` : 'RESERVE HOST: ALL PASS');
process.exit(fails ? 1 : 0);
