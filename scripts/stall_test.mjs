// A layer load that stops moving fails instead of hanging (11-28: the Mac froze at 17 of 19 layers
// for 90 minutes and the crew waited forever).
const ROOT = new URL('..', import.meta.url).pathname;
const { RemoteStage, LOAD_STALL } = await import(ROOT + 'mesh/static/pagehost.mjs');
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
LOAD_STALL.ms = 400;
const silent = { readyState: 1, send() {}, binaryType: '' };       // a device that never finishes
const st = new RemoteStage(silent, 'mac');
st.progress = { got: 100, total: 1000, t: Date.now() };
const t0 = Date.now();
const err = await st.load('m', 0, 2).then(() => null, (e) => e);
check(err && /stalled/.test(err.message) && Date.now() - t0 < 3000, `a frozen load fails (${err && err.message}, ${Date.now() - t0} ms)`);
// a load that keeps moving is left alone
const moving = new RemoteStage({ readyState: 1, send() {}, binaryType: '' }, 'pc');
moving.progress = { got: 0, total: 1000, t: Date.now() };
const tick = setInterval(() => { moving.progress = { ...moving.progress, got: moving.progress.got + 10 }; }, 50);
const r = await Promise.race([moving.load('m', 0, 2).then(() => 'done', (e) => e.message), new Promise((ok) => setTimeout(() => ok('still loading'), 1500))]);
clearInterval(tick);
check(r === 'still loading', `a load that keeps moving keeps going (${r})`);
console.log(fails ? `${fails} FAILED` : 'STALLED LOADS: ALL PASS');
process.exit(fails ? 1 : 0);
