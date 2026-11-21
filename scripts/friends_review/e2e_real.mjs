// Real end-to-end: a real host (Qwen3-0.6B crew + 0.6B Scout), a headless Chrome tab that
// JOINS the pool as a device, and a second Chrome as a user who has not joined.
import { launch, sleep } from './cdp.mjs';
import fs from 'fs';
const DIR = process.argv[2]; const H = 'http://127.0.0.1:8800';
const SH = DIR + '/shots'; fs.mkdirSync(SH, { recursive: true });
const res = []; let sec = '';
const check = (n, ok, d = '') => { res.push({ sec, n, ok: !!ok, d }); console.log(`${ok ? 'PASS' : 'FAIL'} [${sec}] ${n}${d ? ' :: ' + String(d).slice(0, 300) : ''}`); };
const st = async () => (await fetch(H + '/friends/status')).json();
const txt = (sel) => `(document.querySelector(${JSON.stringify(sel)})||{}).textContent||''`;
const lastBot = `[...document.querySelectorAll('#thread .msg.bot')].pop()`;
const stepCls = (k) => `(document.querySelector('#steps li[data-k=${k}]')||{}).className||''`;

const dev = await launch({ dir: DIR });          // the device that joins
const user = await launch({ dir: DIR });         // someone who has not joined
try {
  sec = 'device joins the pool';
  await dev.mobile(true);
  await dev.nav(H + '/worker?token=e2e'); await dev.ev('localStorage.clear()'); await dev.nav(H + '/worker?token=e2e');
  check('consent shown before anything starts', await dev.ev(`getComputedStyle(document.querySelector('#consent')).display !== 'none'`) && (await dev.ev(txt('#log'))) === 'idle');
  await dev.tap('#joinbtn');
  check('step 1: connected to the camp', await dev.waitFor(`${stepCls('connect')} === 'done'`, 20000), await dev.ev(txt('#log')));
  check('step 2: gear checked (real probe)', await dev.waitFor(`${stepCls('check')} === 'done'`, 60000), await dev.ev(txt('#nowline')));
  check('step 3: real layer assignment shown', await dev.waitFor(`${txt('#assign-t')}.includes('Assigned layers')`, 60000), await dev.ev(txt('#assign-t')));
  const sawBytes = await dev.waitFor(`${txt('#dl-t')}.includes('MB') || ${txt('#dl-t')}.includes('already packed')`, 60000);
  check('step 4: download progress in real MB', sawBytes, await dev.ev(txt('#dl-t')));
  await dev.shot(SH + '/r01_device_downloading.png');
  check('step 5: layers ready on this device', await dev.waitFor(`${stepCls('ready')} === 'now' || ${stepCls('ready')} === 'done'`, 120000), await dev.ev(txt('#nowline')));
  check('fox poses follow the steps (clever when ready)', (await dev.ev(`document.querySelector('#joinfox').src`)).includes('clever') || (await dev.ev(`document.querySelector('#joinfox').src`)).includes('complete'));
  await dev.shot(SH + '/r02_device_ready.png');

  sec = 'host sees the device';
  let s = null;
  for (let i = 0; i < 90; i++) { s = await st(); if (s.crew.available) break; await sleep(1000); }
  check('crew model becomes available once the device holds its layers', s.crew.available, JSON.stringify(s.crew));
  check('device counted online + contributing', s.counts.online >= 1 && s.counts.contributing >= 1, JSON.stringify(s.counts));
  for (let i = 0; i < 120 && !s.scout.available; i++) { await sleep(1000); s = await st(); }
  check("Scout's own model (real 0.6B) loaded", s.scout.available, JSON.stringify(s.scout));
  const mem = fs.readFileSync(DIR + '/mem.txt', 'utf8'); check('memory safe', !/WATCHDOG/.test(fs.readFileSync(DIR + '/host.log', 'utf8')), mem.trim());

  sec = 'not-yet-contributing user';
  await user.nav(H + '/'); await user.ev('localStorage.clear()'); await user.nav(H + '/');
  await user.click('#prompt'); await user.type('hi, who are you?'); await user.key('Enter');
  check('quick question: real Scout answer', await user.waitFor(`(${lastBot}).querySelector('.body').textContent.trim().length > 8 && (${lastBot}).textContent.includes('Scout answered')`, 60000), await user.ev(`(${lastBot}||{}).textContent`));
  check('Scout reply labeled with the real model', (await user.ev(`(${lastBot}).querySelector('.who').textContent`)).includes('Qwen3-0.6B'));
  await user.waitFor(`!(${lastBot}).querySelector('.dots') || getComputedStyle((${lastBot}).querySelector('.think')||document.body).display === 'none'`, 2000);
  await sleep(3000);
  await user.click('#prompt'); await user.type('Plan a picnic in three short steps'); await user.key('Enter');
  check('deep request without contributing -> Scout alone, told to join', await user.waitFor(`(${lastBot}).textContent.includes('join the crew to use the shared network')`, 20000), await user.ev(`(${lastBot}||{}).textContent`));
  await user.waitFor(`(${lastBot}).querySelector('.body').textContent.trim().length > 20`, 90000);
  await user.shot(SH + '/r03_user_not_joined.png');

  sec = 'device has joined but done no work yet';
  await dev.ev(`showTab('gear')`); await sleep(500); await dev.ev('refresh()'); await sleep(800);
  const g0 = await dev.ev(txt('#gearbox'));
  check('device card marked "this device"', await dev.ev(`!!document.querySelector('.gear.this')`), g0.slice(0, 200));
  const work0 = (await st()).gear.reduce((a, d) => a + (d.work || 0), 0);
  check('eligibility reflects work so far', work0 > 0 ? g0.includes('contributing') : g0.includes('waiting for your first verified work'), `work=${work0} :: ` + g0.slice(0, 160));

  sec = 'real work flows through the device';
  const r = await fetch(H + '/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: 'Say hello in five words.', max_tokens: 16 }) });
  const out = await r.text();
  check('host operator chat runs through the pool (classic /chat)', r.ok && out.trim().length > 3, out.slice(0, 120));
  await dev.ev(`showTab('chat')`);
  check('device: step 6 "working now" after real forwards', await dev.waitFor(`${txt('#work-t')}.includes('working now')`, 15000), await dev.ev(txt('#work-t')));
  const s2 = await st();
  const mine = s2.gear.find((d) => d.state === 'serving');
  check('verified work counted on the device', mine && mine.work > 0, JSON.stringify(mine));
  await dev.ev(`showTab('gear')`); await sleep(300); await dev.ev('refresh()'); await sleep(800);
  check('contribution unlocks the crew for this device', (await dev.ev(txt('#gearbox'))).includes('You can use the crew'), (await dev.ev(txt('#gearbox'))).slice(0, 200));
  await dev.shot(SH + '/r04_device_gear_eligible.png');

  sec = 'contributing device asks the crew';
  await dev.ev(`showTab('chat')`);
  await dev.tap('#prompt'); await dev.type('Plan a picnic in three short steps'); await dev.tap('#ask button[type=submit]');
  check('deep request -> "Calling in the crew!"', await dev.waitFor(`(${lastBot}) && (${lastBot}).querySelector('.st') && (${lastBot}).querySelector('.st').textContent === 'Calling in the crew!'`, 10000), await dev.ev(`(${lastBot}||{}).textContent`));
  check('reason on the card', (await dev.ev(`(${lastBot}).textContent`)).includes('Scout called the crew'));
  const busy = await (async () => { for (let i = 0; i < 40; i++) { const x = await st(); if (x.counts.active > 0) return x; await sleep(250); } return null; })();
  check('host: device active during the crew answer', !!busy, busy ? JSON.stringify(busy.counts) : 'never active');
  check('real crew answer arrives', await dev.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!' && (${lastBot}).querySelector('.inner .body').textContent.trim().length > 20`, 180000), await dev.ev(`(${lastBot}).querySelector('.crew').textContent`));
  check('toast on completion', await dev.ev(`getComputedStyle(document.querySelector('#toast')).display !== 'none'`));
  await dev.shot(SH + '/r05_device_crew_answer.png');
  const answer = await dev.ev(`((${lastBot}).querySelector('.inner .body')||{}).textContent||''`);
  console.log('CREW ANSWER:', answer.slice(0, 400));
  const s3 = await st();
  check('host: since-open counters include the crew job', s3.since.crew_jobs >= 1 && s3.since.crew_words > 0, JSON.stringify(s3.since));
  check('verified work grew during the crew answer', s3.gear.find((d) => d.state === 'serving').work > mine.work, `${mine.work} -> ${s3.gear.find((d) => d.state === 'serving').work}`);

  sec = 'map + gear on real data';
  await user.ev(`showTab('map')`); await sleep(400); await user.ev('refresh()'); await sleep(800);
  check('map: one honest camp, no DEMO banner, no fake trails', (await user.ev(`document.querySelectorAll('table.regions tbody tr').length`)) === 1 && !(await user.ev(`getComputedStyle(document.querySelector('.demo')).display !== 'none'`)) && !(await user.ev(`!!document.querySelector('.trail')`)));
  check('map badges show the real crew job', (await user.ev(txt('.badges'))).includes('Crew solved'));
  await user.shot(SH + '/r06_real_map.png');
  check('no console errors (user)', user.errors.filter((e) => !/503.*\/jobs/.test(e)).length === 0, user.errors.join(' | '));
  check('no console errors (device)', dev.errors.filter((e) => !/503.*\/jobs/.test(e)).length === 0, dev.errors.join(' | '));
} finally {
  dev.close(); user.close();
  fs.writeFileSync(DIR + '/e2e_results.json', JSON.stringify(res, null, 1));
  const f = res.filter((x) => !x.ok);
  console.log(`\n${res.length - f.length}/${res.length} passed`); f.forEach((x) => console.log(`FAIL [${x.sec}] ${x.n} :: ${x.d}`));
  console.log('MEM:', fs.readFileSync(DIR + '/mem.txt', 'utf8').trim());
}
