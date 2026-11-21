// REAL test of Scout's pool (ask Butch first). Two headless Chrome tabs join a real
// host as devices; the host should put Scout's small model on a device pool,
// answer through it, then fall back to the host Mac's Scout when a pool device leaves.
import { launch, sleep } from './cdp.mjs';
import fs from 'fs';
const DIR = process.argv[2], H = 'http://127.0.0.1:8800';
const res = []; const check = (n, ok, d = '') => { res.push({ n, ok: !!ok, d: String(d).slice(0, 400) }); console.log(`${ok ? 'PASS' : 'FAIL'} ${n}${d ? ' :: ' + String(d).slice(0, 400) : ''}`); };
const st = async () => (await fetch(H + '/friends/status')).json();
const log = () => fs.readFileSync(DIR + '/host.log', 'utf8');
const ask = async (q) => {
  const j = await (await fetch(H + '/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode: 'light', messages: [{ role: 'user', content: q }], max_tokens: 40 }) })).json();
  let x = j; for (let i = 0; i < 240 && !['ready', 'failed'].includes(x.status); i++) { await sleep(500); x = await (await fetch(H + '/jobs/' + j.id)).json(); }
  return x;
};
const tabs = [await launch({ dir: DIR }), await launch({ dir: DIR })];
setTimeout(() => { console.log('TIMEOUT'); tabs.forEach((t) => t.close()); process.exit(2); }, 600000);
try {
  for (const t of tabs) { await t.nav(H + '/?token=e2e'); await t.ev('localStorage.clear()'); await t.nav(H + '/?token=e2e'); await sleep(500); await t.click('#joinbtn'); }
  let ok = false;
  for (let i = 0; i < 300 && !ok; i++) { await sleep(1000); ok = /"event": "scout_pool"/.test(log()) && /"event": "chat_ready"/.test(log()); }
  check('host puts Scout on a pool of devices', /"event": "scout_pool"/.test(log()), (log().match(/\{"event": "scout_plan".*\}/) || [''])[0]);
  check('crew chain ready too', /"event": "chat_ready"/.test(log()));
  const s1 = await st();
  check('status: Scout runs on the pool', s1.scout.where === 'pool', JSON.stringify(s1.scout));
  const a = await ask('Name three colors of the rainbow.');
  console.log('POOL SCOUT:', JSON.stringify(a.text), a.model);
  check('answer comes from the pool', a.status === 'ready' && /pool of devices/.test(a.model || ''), a.model);
  fs.writeFileSync(DIR + '/pool_text.txt', (a.text || '').trim());
  // a pool device leaves: the Mac's Scout answers
  const poolNames = s1.scout.pool ? s1.scout.pool.devices : [];
  const gear = s1.gear.filter((d) => d.pool === 'scout');
  check('a device is marked as Scout\'s pool in Gear', gear.length >= 1, JSON.stringify(s1.gear.map((d) => [d.name, d.pool, d.layers])));
  // close the tab carrying Scout (the one whose page says "(Scout)")
  let closed = false;
  for (const t of tabs) { if (!closed && await t.ev(`typeof WK !== 'undefined' && WK.pool === 'scout'`)) { t.close(); closed = true; } }
  check('closed the Scout pool tab', closed, poolNames.join(','));
  for (let i = 0; i < 60 && !/scout_pool_lost/.test(log()); i++) await sleep(1000);
  check('host notices the pool device left', /scout_pool_lost/.test(log()));
  const b = await ask('Say hello in five words.');
  check('Scout still answers (host Mac or a new pool)', b.status === 'ready' && (b.text || '').trim().length > 3, `${b.model} :: ${b.text}`);
} finally {
  tabs.forEach((t) => { try { t.close(); } catch (e) {} });
  fs.writeFileSync(DIR + '/scout_pool_results.json', JSON.stringify(res, null, 1));
  console.log(`\n${res.filter((r) => r.ok).length}/${res.length} passed`);
}
