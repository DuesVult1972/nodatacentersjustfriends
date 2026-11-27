// Fair share at the host (11-27): a few answers at once, contributors first in line,
// one question running + one waiting per person.   node scripts/fairqueue_test.mjs
const { FairQueue } = await import(new URL('../mesh/static/contribute.mjs', import.meta.url).pathname);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const q = new FairQueue(2, 2);
const order = [];
const job = (name, ms = 50) => async () => { order.push(name); await sleep(ms); return name; };
const all = [q.run('v1', 0, job('v1a')), q.run('v2', 0, job('v2a')),         // fill both slots
             q.run('v3', 0, job('v3a')), q.run('c1', 1, job('c1a')), q.run('v1', 0, job('v1b')), q.run('c2', 1, job('c2a'))];
let refused = null;
try { await q.run('v1', 0, job('v1c')); } catch (e) { refused = e.message; }
await Promise.all(all);
check(order.slice(0, 2).join() === 'v1a,v2a', 'two at once');
check(order.slice(2, 4).join() === 'c1a,c2a', `contributors jump the line (order ${order.join(' ')})`);
check(order.slice(4).join() === 'v3a,v1b', 'visitors in the order they asked');
check(!!refused, 'a third question from one person while two are in: refused');
check(q.running === 0 && q.queued === 0 && q.mine.size === 0, 'nothing left over');
console.log(fails ? `${fails} FAILED` : 'FAIR QUEUE: ALL PASS');
process.exit(fails ? 1 : 0);
