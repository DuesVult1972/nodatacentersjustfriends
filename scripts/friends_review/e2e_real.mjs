// REAL end-to-end for the V3 app: a real host (Qwen3-0.6B crew + 0.6B Scout, strict
// mode), a headless phone-sized Chrome that runs the device check and JOINS the pool,
// and a second Chrome as a user who has not joined. Started by run_real.sh (ask Butch).
import { launch, sleep } from './cdp.mjs';
import fs from 'fs';
const DIR = process.argv[2]; const H = 'http://127.0.0.1:8800';
const SH = DIR + '/shots'; fs.mkdirSync(SH, { recursive: true });
const res = []; let sec = '';
const check = (n, ok, d = '') => { res.push({ sec, n, ok: !!ok, d: String(d).slice(0, 400) }); console.log(`${ok ? 'PASS' : 'FAIL'} [${sec}] ${n}${d ? ' :: ' + String(d).slice(0, 400) : ''}`); };
const st = async () => (await fetch(H + '/friends/status')).json();
const post = async (p, b) => (await fetch(H + p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) })).json();
const txt = (sel) => `((document.querySelector(${JSON.stringify(sel)})||{}).textContent||'')`;
const visible = (sel) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).display !== 'none' && !e.closest('[hidden]'); })()`;
const stepCls = (k) => `((document.querySelector('#steps li[data-k=${k}]')||{}).className||'')`;
const thread = `document.querySelector('#thread').textContent`;
const lastBody = `([...document.querySelectorAll('#thread .say .body')].pop()||{textContent:''}).textContent`;
const lastQ = `[...document.querySelectorAll('#thread .say .step')].pop()`;
async function say(s, text, tap) {
  if (tap) await s.tap('#prompt'); else await s.click('#prompt');
  await s.type(text);
  if (tap) await s.tap('#ask button[type=submit]'); else await s.key('Enter');
}

const dev = await launch({ dir: DIR });          // the device that joins
const user = await launch({ dir: DIR });         // someone who has not joined
try {
  sec = 'device check + join (real engine)';
  await dev.mobile(true);
  await dev.nav(H + '/?token=e2e'); await dev.ev('localStorage.clear()'); await dev.nav(H + '/?token=e2e'); await sleep(800);
  check('first visit opens the device check', (await dev.ev(`(document.querySelector('main.view:not([hidden])')||{}).id`)) === 'v-welcome');
  check('nothing starts before the tap', (await dev.ev(txt('#log'))) === 'idle');
  await dev.tap('#joinbtn');
  check('stage 1: device identified (real signature)', await dev.waitFor(`${stepCls('identify')} === 'done'`, 20000), await dev.ev(txt('#steps li[data-k=identify]')));
  check('stage 2: joined the camp', await dev.waitFor(`${stepCls('connect')} === 'done'`, 30000), await dev.ev(txt('#log')));
  check('stage 3+4: real speed + memory test', await dev.waitFor(`${stepCls('memory')} === 'done'`, 90000),
    (await dev.ev(txt('#steps li[data-k=speed]'))) + ' | ' + (await dev.ev(txt('#steps li[data-k=memory]'))));
  check('stage 5: real layers, proven one at a time', await dev.waitFor(`${txt('#steps li[data-k=load]')}.includes('proven')`, 90000), await dev.ev(txt('#steps li[data-k=load]')));
  await dev.shot(SH + '/r01_device_loading.png');
  check('stage 6: online and contributing', await dev.waitFor(`${stepCls('online')} === 'done'`, 240000), await dev.ev(txt('#nowline')) + ' | ' + await dev.ev(txt('#steps li[data-k=load]')));
  check('Scout: Hooray', await dev.waitFor(`${txt('#wl-h1')}.includes('Hooray') && ${visible('#wl-go')}`, 5000));
  await dev.shot(SH + '/r02_device_ready.png');
  await dev.tap('#wl-go');
  check('Let\'s go -> Home (device keeps helping)', await dev.waitFor(`location.hash === '#home'`, 3000));

  sec = 'host sees the device';
  let s = null;
  for (let i = 0; i < 90; i++) { s = await st(); if (s.crew.available) break; await sleep(1000); }
  check('crew model available once the device holds its layers', s.crew.available, JSON.stringify(s.crew));
  check('device online + contributing', s.counts.online >= 1 && s.counts.contributing >= 1, JSON.stringify(s.counts));
  for (let i = 0; i < 120 && !s.scout.available; i++) { await sleep(1000); s = await st(); }
  check("Scout's own model (real 0.6B) loaded", s.scout.available, JSON.stringify(s.scout));

  sec = 'Scout words a clarifying question (real model)';
  const q2 = await post('/scout/clarify', { goal: 'Plan a picnic for my family', qa: [{ label: 'Who', q: 'Who is this for, and how many people?', a: 'Four of us, two kids' }] });
  console.log('SCOUT QUESTION:', JSON.stringify(q2));
  check('question 2 comes back usable (Scout\'s or the bank\'s)', !q2.done && q2.question.endsWith('?'), q2.source + ': ' + q2.question);

  sec = 'user who has not joined';
  await user.nav(H + '/'); await user.ev('localStorage.clear()'); await user.nav(H + '/'); await sleep(800);
  check('no invite link: Scout says so, offers a look around', (await user.ev(txt('#wl-h1'))).includes('invite link'));
  await user.click('#wl-look');
  await say(user, 'hi, who are you?');
  check('quick question: real Scout answer', await user.waitFor(`${lastBody}.trim().length > 8 && ${thread}.includes('Scout answered')`, 60000), await user.ev(thread));
  check('labeled with the real model', (await user.ev(`[...document.querySelectorAll('#thread .who')].pop().textContent`)).includes('Qwen3-0.6B'));
  await sleep(1500);
  await say(user, 'Plan a picnic in three short steps');
  check('crew-sized but not contributing: told why', await user.waitFor(`${thread}.includes('the crew is for friends who help carry it')`, 20000), await user.ev(thread));
  check('Scout still answers it', await user.waitFor(`${thread}.includes('Scout answered') && ${lastBody}.trim().length > 20`, 90000));
  await user.shot(SH + '/r03_user_not_joined.png');

  sec = 'device has joined, no work yet';
  await dev.ev(`go('gear')`); await sleep(500); await dev.ev('refresh()'); await sleep(800);
  check('device card marked "this device"', await dev.ev(`!!document.querySelector('.gear.this')`), (await dev.ev(txt('#gearbox'))).slice(0, 200));
  check('"This device" card with Stop helping', await dev.ev(visible('#stop-help')));

  sec = 'real work flows through the device';
  const r = await fetch(H + '/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: 'Say hello in five words.', max_tokens: 16 }) });
  const out = await r.text();
  check('host chat runs through the pool', r.ok && out.trim().length > 3, out.slice(0, 120));
  check('device: step 6 working now', await dev.waitFor(`WK.work === 'working now'`, 15000), await dev.ev('WK.work'));
  const s2 = await st(); const mine = s2.gear.find((d) => d.this === false && d.state === 'serving') || s2.gear.find((d) => d.state === 'serving');
  check('verified work counted', mine && mine.work > 0, JSON.stringify(mine));
  await dev.ev('refresh()'); await sleep(900);
  check('contribution unlocks the crew', (await dev.ev(txt('#gearbox'))).includes('You can use the crew'), (await dev.ev(txt('#gearbox'))).slice(0, 200));
  await dev.shot(SH + '/r04_device_gear.png');

  sec = 'contributing device: prompt-builder -> crew (real)';
  await dev.tap('nav.tabs button[data-tab=home]');
  await say(dev, 'Plan a picnic in three short steps', true);
  check('Scout: crew-sized, builds a prompt', await dev.waitFor(`${thread}.includes('Let me help build the prompt for the crew')`, 15000), await dev.ev(thread));
  check('question 1', await dev.waitFor(`(${lastQ}) && (${lastQ}).textContent.includes('question 1 of')`, 10000));
  await dev.tap('.chips.live .chip:nth-child(2)');
  check('question 2 (Scout\'s model may word it)', await dev.waitFor(`(${lastQ}).textContent.includes('question 2 of')`, 30000),
    await dev.ev(`[...document.querySelectorAll('#thread .say .q')].pop().textContent`));
  await dev.tap('[data-act=enough]');
  check('brief built', await dev.waitFor(visible('[data-act=send-brief]'), 15000), await dev.ev(`(document.querySelector('.brief textarea')||{}).value`));
  await dev.shot(SH + '/r05_brief.png');
  await dev.tap('[data-act=send-brief]');
  check('"be back soon" + crew card', await dev.waitFor(`${thread}.includes('be back soon') && !!document.querySelector('.crew')`, 5000));
  const busy = await (async () => { for (let i = 0; i < 40; i++) { const x = await st(); if (x.counts.active > 0) return x; await sleep(250); } return null; })();
  check('host: device computing during the crew answer', !!busy, busy ? JSON.stringify(busy.counts) : 'never active');
  check('real crew answer arrives', await dev.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent === 'The crew figured it out!' && [...document.querySelectorAll('.crew .body')].pop().textContent.trim().length > 20`, 240000),
    await dev.ev(`[...document.querySelectorAll('.crew')].pop().textContent`));
  check('ready toast on the phone', await dev.waitFor(`getComputedStyle(document.querySelector('#toast')).display !== 'none'`, 3000));
  await dev.shot(SH + '/r06_crew_answer.png');
  console.log('CREW ANSWER:', (await dev.ev(`[...document.querySelectorAll('.crew .body')].pop().textContent`)).slice(0, 400));
  const s3 = await st();
  check('since-open counters include the crew job', s3.since.crew_jobs >= 1 && s3.since.crew_words > 0, JSON.stringify(s3.since));

  sec = 'map on real data';
  await user.ev(`go('map')`); await sleep(400); await user.ev('refresh()'); await sleep(900);
  check('one honest camp, no DEMO banner, no fake trails', (await user.ev(`document.querySelectorAll('table.regions tbody tr').length`)) === 1 && !(await user.ev(visible('.demo'))) && !(await user.ev(`!!document.querySelector('.trail')`)));
  check('badge shows the real crew job', (await user.ev(txt('.badges'))).includes('Crew solved'));
  await user.shot(SH + '/r07_map.png');
  check('no console errors (user)', user.errors.filter((e) => !/503/.test(e)).length === 0, user.errors.join(' | '));
  check('no console errors (device)', dev.errors.filter((e) => !/503/.test(e)).length === 0, dev.errors.join(' | '));
} finally {
  dev.close(); user.close();
  fs.writeFileSync(DIR + '/e2e_results.json', JSON.stringify(res, null, 1));
  const f = res.filter((x) => !x.ok);
  console.log(`\n${res.length - f.length}/${res.length} passed`); f.forEach((x) => console.log(`FAIL [${x.sec}] ${x.n} :: ${x.d}`));
  console.log('MEM:', fs.readFileSync(DIR + '/mem.txt', 'utf8').trim());
}
