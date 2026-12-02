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
// 12-02 (alpha): one person's 4-part wave fills every slot, then their next wave queues; someone else
// asks: the next free slot goes to them, not to the brief's next part
{
  const q2 = new FairQueue(4, 9), seen = [];
  const j2 = (name, ms) => async () => { seen.push(name); await sleep(ms); };
  const wave1 = [1, 2, 3, 4].map((i) => q2.run('brief', 0, j2('b' + i, 60 + i * 20)));
  await sleep(5);
  const wave2 = [5, 6, 7, 8].map((i) => q2.run('brief', 0, j2('b' + i, 40)));
  await sleep(5);
  const other = q2.run('friend', 0, j2('friend', 30));
  await Promise.all([...wave1, ...wave2, other]);
  check(seen.indexOf('friend') === 4, `a newcomer gets the next free slot ahead of a brief's next parts (order ${seen.join(' ')})`);
  const q3 = new FairQueue(4, 9), seen3 = [];
  await Promise.all([1, 2, 3, 4].map((i) => q3.run('alone', 0, async () => { seen3.push(Date.now()); await sleep(40); })));
  check(Math.max(...seen3) - Math.min(...seen3) < 20 && q3.runningBy.size === 0, 'alone, a brief still runs all 4 parts at once');
}
console.log(fails ? `${fails} FAILED` : 'FAIR QUEUE: ALL PASS');
process.exit(fails ? 1 : 0);
