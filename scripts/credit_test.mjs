// Contribution credit at the host (11-27): PageFleet counts the words each device helped write,
// by layers carried, and hands the count over once (takeWork).
//   node scripts/credit_test.mjs
const ROOT = new URL('..', import.meta.url).pathname;
const { PageFleet } = await import(ROOT + 'mesh/static/pagefleet.mjs');
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const f = new PageFleet({ model: { layers: 28, layer_bytes: 1e6 }, edges: null });
clearInterval(f.beat);
const sA = {}, sB = {}, sLocal = {}, sIdle = {};
f.devices.set('aaaa1', { name: 'aaaa1', alive: true, loaded: [0, 12], stage: sA });
f.devices.set('bbbb2', { name: 'bbbb2', alive: true, loaded: [12, 24], stage: sB });
f.devices.set('idle3', { name: 'idle3', alive: true, loaded: null, stage: sIdle });
f.local = { range: [24, 28], stage: sLocal };
f.stages = [sA, sB, sLocal];
let words = 0;
f.coordinator = { generateIds: async (ids, n, o) => { for (let i = 0; i < n; i++) o.onToken(i); return { ids: [] }; } };
f.ready = async () => {};
await f.generate([1, 2], 7, { onToken: () => words++ });
check(words === 7, 'the asker still gets every word');
const w = f.takeWork();
console.log('     ', JSON.stringify(w));
check(w.served === 7, '7 words answered');
check(w.work.aaaa1.words === 7 && w.work.aaaa1.layer_words === 84, 'device A: 7 words x 12 layers');
check(w.work.bbbb2.layer_words === 84 && w.work['@host'].layer_words === 28, 'device B 12 layers, the host 4');
check(!w.work.idle3, 'a device with no layers in the chain earns no words');
const again = f.takeWork();
check(again.served === 0 && Object.keys(again.work).length === 0, 'each word is handed over once');
// an answer that fails part-way still credits the words the crew really computed
const failing = { generateIds: async (ids, n, o) => { o.onToken(1); o.onToken(2); throw new Error('link closed'); } };
f.coordinator = failing;
f._schedule = () => { f.coordinator = failing; };      // the re-plan comes back with the same chain
let restarted = 0;
try { await f.generate([1], 5, { onToken: () => {}, onRestart: () => restarted++ }); } catch (e) {}
check(f.takeWork().work.aaaa1.words === 6, 'words computed before a drop still count (3 tries x 2)');
console.log(fails ? `${fails} FAILED` : 'CREDIT: ALL PASS');
process.exit(fails ? 1 : 0);
