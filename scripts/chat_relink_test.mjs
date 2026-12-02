// 12-02 (live: an iPad's link to the meeting point dropped mid Deep Brief; the host never heard its
// relayed link close, kept its 4 parts counted as running, and turned every retry away "one at a
// time, please"): a device's newer link ends what its older link carried, so the retries go ahead.
//   node scripts/chat_relink_test.mjs
import { Contributor, FairQueue } from '../mesh/static/contribute.mjs';
import { linkPair } from '../mesh/static/pagehost.mjs';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const c = Object.create(Contributor.prototype);
const logs = [];
Object.assign(c, { queue: new FairQueue(4, 5), log: (e) => logs.push(e), _priority: () => 0, role: 'host', kit: {},
  fleet: { inFlight: 0, devices: new Map(), directChain: () => null, directWhyNot: () => 'test', endHidden() {} } });
const open = (from) => {
  const [hostEnd, askerEnd] = linkPair(0);
  const got = []; askerEnd.onmessage = (ev) => { try { got.push(JSON.parse(ev.data)); } catch (e) {} };
  c._serveChat(hostEnd, from);
  return { askerEnd, hostEnd, got, begin: (id) => askerEnd.send(JSON.stringify({ op: 'begin', id, session: 'sess' + id + 'xx', direct: true })) };
};
// the old link: 5 questions running (a wave of 4 + 1), then the asker loses it but the host never hears
const A = open('ipad');
for (let i = 1; i <= 5; i++) A.begin('a' + i);
await sleep(100);
check(A.got.filter((m) => m.op === 'go').length === 4 && A.got.filter((m) => m.op === 'queued').length === 1, `the old link carries 5 questions (4 going, 1 in line)`);
A.askerEnd.onmessage = null;                         // gone for the asker; the host still thinks it's open
// a sixth on the same link would be turned away (the rule itself stays)
// the asker comes back on a new link and asks again
const B = open('ipad');
for (let i = 1; i <= 4; i++) B.begin('b' + i);
await sleep(100);
const goB = B.got.filter((m) => m.op === 'go').length, errB = B.got.filter((m) => m.op === 'error');
check(goB === 4 && !errB.length, `the newer link's questions go ahead (${goB} going${errB.length ? ', turned away: ' + errB[0].error : ''})`);
check(logs.some((e) => e.event === 'chat_link_replaced' && e.carried === 4), 'the host logs that the older link (4 running) was replaced');
check(A.hostEnd.readyState === 3, 'the older link is closed by the host');
// a different device is not affected
const D = open('pc'); D.begin('d1'); await sleep(50);
check(D.got.some((m) => m.op === 'go' || m.op === 'queued') && B.hostEnd.readyState === 1 && !logs.some((e) => e.event === 'chat_link_replaced' && e.from === 'pc'), 'another device opening a link leaves this one alone');
console.log(fails ? `${fails} FAILED` : 'CHAT RELINK: ALL PASS');
process.exit(fails ? 1 : 0);
