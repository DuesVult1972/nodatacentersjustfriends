// Plans reuse the layers devices already hold (11-28: the Mac re-downloaded on every reload)
import { stickyOrder, rangesFromPlan } from '../mesh/static/planner.mjs';
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const span = (a, b) => new Set([...Array(b - a).keys()].map((i) => a + i));
const plan = { layers: { PC: 36, Mac: 12, iPad: 0 } };
// the Mac saved 36-48 last time; the planner listed the Mac first (which would give it 0-12)
let r = rangesFromPlan(plan, stickyOrder(plan, ['Mac', 'PC', 'iPad'], new Map([['Mac', span(36, 48)], ['PC', span(0, 36)]])));
check(JSON.stringify(r.ranges[r.names.indexOf('Mac')]) === '[36,48]', 'the Mac gets back the layers it saved (36-48)');
// nobody holds anything: order unchanged
r = rangesFromPlan(plan, stickyOrder(plan, ['Mac', 'PC'], new Map()));
check(r.names[0] === 'Mac', 'nothing saved anywhere: the order stays as planned');
// a new device joins with nothing saved: the others keep theirs
const p2 = { layers: { PC: 30, Mac: 12, New: 6 } };
r = rangesFromPlan(p2, stickyOrder(p2, ['New', 'Mac', 'PC'], new Map([['PC', span(0, 36)], ['Mac', span(36, 48)]])));
check(JSON.stringify(r.ranges[r.names.indexOf('PC')]) === '[0,30]' && JSON.stringify(r.ranges[r.names.indexOf('Mac')]) === '[30,42]' || JSON.stringify(r.ranges[r.names.indexOf('Mac')]) === '[36,48]', 'a device joining keeps the others on (most of) their layers');
console.log(fails ? `${fails} FAILED` : 'STICKY PLANS: ALL PASS');
process.exit(fails ? 1 : 0);
