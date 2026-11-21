// Hands-on review of the Friends V2 pages: real clicks/taps/keys + the server state behind them.
import { launch, sleep } from './cdp.mjs';
import fs from 'fs';

const DIR = process.argv[2];
// non-host device tests: a third demo server with QWENMESH_LOCAL_IS_HOST=0
const B = 'http://127.0.0.1:8790', E = 'http://127.0.0.1:8791', L = 'http://127.0.0.1:8792';
const SHOTS = DIR + '/shots'; fs.mkdirSync(SHOTS, { recursive: true });
const results = []; let section = '';
const check = (name, ok, detail = '') => { results.push({ section, name, ok: !!ok, detail }); console.log(`${ok ? 'PASS' : 'FAIL'} [${section}] ${name}${detail ? ' :: ' + detail : ''}`); };
const api = async (path, opt) => (await fetch(B + path, opt)).json();
const demoSet = (q) => fetch(B + '/demo/set?' + q).then((r) => r.json());
const txt = (sel) => `(document.querySelector(${JSON.stringify(sel)})||{}).textContent||''`;
const lastBot = `[...document.querySelectorAll('#thread .msg.bot')].pop()`;
const visible = (sel) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).display !== 'none'; })()`;
async function step(s, name, fn) { try { await fn(); } catch (e) { check(name, false, 'threw: ' + e.message); } }

const s = await launch({ dir: DIR });
try {
  // ======================================================================
  section = 'desktop: first load';
  await s.nav(B + '/'); await s.ev('localStorage.clear()'); await s.nav(B + '/');
  check('greeting shown', (await s.ev(txt('.bubble h1'))).includes('What do we want to compute today?'));
  check('hero fox loaded (image decoded)', await s.ev(`document.querySelector('.hero img').complete && document.querySelector('.hero img').naturalWidth > 0`));
  check('hero fox animating (wave)', (await s.ev(`getComputedStyle(document.querySelector('.hero img')).animationName`)).includes('wave'));
  check('DEMO banner visible on demo data', await s.ev(visible('.demo')));
  check('friends pulse shows live count', await s.waitFor(`${txt('#pulse')}.includes('4 friends')`, 6000), await s.ev(txt('#pulse')));
  check('composer focusable + empty', await s.ev(`document.querySelector('#prompt').value === ''`));
  check('no Light/Heavy switch anywhere', !(await s.ev(`!!document.querySelector('#m-light, #m-heavy, .seg')`)));
  check('all fox images on page load', await s.ev(`[...document.images].every(i => i.complete && i.naturalWidth > 0)`));
  await s.shot(SHOTS + '/d01_first_load.png');

  section = 'desktop: composer';
  await step(s, 'empty send does nothing', async () => {
    await s.click('#ask button[type=submit]');
    check('empty send does nothing', (await s.ev(`document.querySelectorAll('#thread .msg').length`)) === 0);
  });
  await step(s, 'shift+enter adds newline, does not send', async () => {
    await s.click('#prompt'); await s.type('line one'); await s.key('Enter', 8); await s.type('line two');
    const v = await s.ev(`document.querySelector('#prompt').value`);
    check('shift+enter adds newline, does not send', v.includes('\n') && (await s.ev(`document.querySelectorAll('#thread .msg').length`)) === 0, JSON.stringify(v));
    check('typing pauses the fox (body.typing)', await s.ev(`document.body.classList.contains('typing')`));
    await sleep(1400);
    check('fox resumes after typing stops', !(await s.ev(`document.body.classList.contains('typing')`)));
    await s.ev(`document.querySelector('#prompt').value=''`);
  });

  section = 'desktop: quick question -> Scout';
  await step(s, 'quick', async () => {
    await s.click('#prompt'); await s.type('hi there'); await s.key('Enter');
    check('user bubble appears', (await s.ev(txt('#thread .msg.user'))) === 'hi there');
    check('composer clears after send', (await s.ev(`document.querySelector('#prompt').value`)) === '');
    check('hero collapses once chatting', !(await s.ev(visible('.hero'))));
    const thinking = await s.waitFor(`${lastBot} && ${lastBot}.textContent.includes('thinking') || (${lastBot}||{}).textContent?.includes('demo answer')`, 3000);
    check('Scout thinking state or answer shows', thinking);
    check('Scout answer streams in', await s.waitFor(`(${lastBot}).querySelector('.body').textContent.includes('No model ran')`, 8000));
    check('answer labeled as Scout + model', (await s.ev(`(${lastBot}).querySelector('.who').textContent`)).startsWith('Scout'));
    check('routing reason shown', (await s.ev(`(${lastBot}).textContent`)).includes('Scout answered: a quick one'));
    check('fox switches to happy (talking) as words arrive', (await s.ev(`(${lastBot}).querySelector('img').src`)).endsWith('happy.webp'));
    check('no crew card for Scout answer', !(await s.ev(`getComputedStyle((${lastBot}).querySelector('.crew')).display !== 'none'`)));
  });

  section = 'desktop: deep request -> crew';
  await step(s, 'deep', async () => {
    await s.click('#prompt'); await s.type('Plan a 3-day launch for my food truck');
    await s.click('#ask button[type=submit]');                   // mouse this time
    check('crew card appears', await s.waitFor(`getComputedStyle((${lastBot}).querySelector('.crew')).display !== 'none'`, 3000));
    check('"Calling in the crew!" shown at escalation', await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'Calling in the crew!'`, 1500), await s.ev(`(${lastBot}).querySelector('.st').textContent`));
    check('fox whistles (calling pose + whistle)', (await s.ev(`(${lastBot}).querySelector('img').src`)).endsWith('calling.webp') && (await s.ev(`getComputedStyle((${lastBot}).querySelector('img')).animationName`)).includes('whistle'));
    check('reason on card', (await s.ev(`(${lastBot}).textContent`)).includes('Scout called the crew'));
    check('Call off button visible + reachable', (await s.box(`#thread .msg.bot:last-child .band .btn`)).hit);
    await s.shot(SHOTS + '/d02_calling_crew.png');
    check('then "The crew is working…" + map pose', await s.waitFor(`(${lastBot}).querySelector('.st').textContent.startsWith('The crew is working') && (${lastBot}).querySelector('img').src.endsWith('map.webp')`, 4000));
    const st = await api('/friends/status');
    check('server: 3 devices active during crew answer', st.counts.active === 3, JSON.stringify(st.counts));
    check('crew text streams into card', await s.waitFor(`(${lastBot}).querySelector('.inner .body') && (${lastBot}).querySelector('.inner .body').textContent.length > 10`, 6000));
    await s.shot(SHOTS + '/d03_crew_working.png');
    check('done: "The crew figured it out!"', await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000));
    check('fox cheers (complete pose)', (await s.ev(`(${lastBot}).querySelector('img').src`)).endsWith('complete.webp'));
    check('Call off hidden when done', !(await s.ev(visible('#thread .msg.bot:last-child .band .btn'))));
    check('toast pops', await s.ev(visible('#toast')));
    check('toast sits below the header, not over it', await s.ev(`document.querySelector('#toast').getBoundingClientRect().top >= document.querySelector('header.top').getBoundingClientRect().bottom`));
    await s.shot(SHOTS + '/d04_crew_done_toast.png');
    await s.click('#toast');
    check('toast click hides it', !(await s.ev(visible('#toast'))));
    const st2 = await api('/friends/status');
    check('server: crew job counted in since-open stats', st2.since.crew_jobs >= 1, JSON.stringify(st2.since));
    check('server: active back to 0 after answer', st2.counts.active === 0);
  });

  section = 'desktop: call off';
  await step(s, 'calloff', async () => {
    await s.click('#prompt'); await s.type('Compare three pricing strategies in depth'); await s.key('Enter');
    await s.waitFor(`(${lastBot}).querySelector('.band .btn') && getComputedStyle((${lastBot}).querySelector('.band .btn')).display !== 'none'`, 3000);
    const job = await s.ev(`(${lastBot}).id.slice(2)`);
    await s.click('#thread .msg.bot:last-child .band .btn');
    check('card shows "Called off."', await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'Called off.'`, 4000), await s.ev(`(${lastBot}).querySelector('.st').textContent`));
    check('server: job cancelled', (await api('/jobs/' + job)).status === 'cancelled');
    check('no toast for a called-off job', !(await s.ev(visible('#toast'))));
  });

  section = 'desktop: steering in plain words';
  await step(s, 'steer', async () => {
    await s.click('#prompt'); await s.type('ask the crew: what is 2+2'); await s.key('Enter');
    check('"ask the crew" -> crew', await s.waitFor(`(${lastBot}).textContent.includes('you asked for the crew')`, 4000));
    await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000);
    await s.click('#prompt'); await s.type('just you, Scout: plan my week'); await s.key('Enter');
    check('"just you, Scout" -> Scout even with "plan"', await s.waitFor(`(${lastBot}).textContent.includes('you asked Scout to answer')`, 4000));
    await s.waitFor(`(${lastBot}).querySelector('.body').textContent.includes('No model ran')`, 8000);
  });

  section = 'desktop: Scout keeps chatting while the crew works';
  await step(s, 'parallel', async () => {
    await s.click('#prompt'); await s.type('Write a detailed report on food truck permits'); await s.key('Enter');
    await s.waitFor(`(${lastBot}).querySelector('.st').textContent.startsWith('Calling')`, 3000);
    const crewKey = await s.ev(`(${lastBot}).id`);
    await s.click('#prompt'); await s.type('thanks!'); await s.key('Enter');
    check('Scout answers while crew still working', await s.waitFor(`(${lastBot}).querySelector('.body').textContent.includes('No model ran') && document.getElementById('${crewKey}').querySelector('.st').textContent.startsWith('The crew is working')`, 6000));
    await s.click('#prompt'); await s.type('ok cool'); await s.key('Enter');
    check('crew card flags it answers an earlier question', await s.waitFor(`[...document.getElementById('${crewKey}').querySelectorAll('.inner .note')].some(n => n.textContent.includes('earlier question') && getComputedStyle(n).display !== 'none')`, 4000));
    check('only the newest Scout message animates', await s.ev(`[...document.querySelectorAll('#thread .msg.bot img')].slice(0, -1).every(i => i.className === 'fox' || i.closest('.msg') === document.getElementById('${crewKey}'))`));
    await s.waitFor(`document.getElementById('${crewKey}').querySelector('.st').textContent === 'The crew figured it out!'`, 20000);
  });

  section = 'desktop: no flicker while polling';
  await step(s, 'flicker', async () => {
    await s.click('#prompt'); await s.type('Plan a weekend menu'); await s.key('Enter');
    await sleep(300);
    const n1 = await s.ev(`(() => { window.__mark = [...document.querySelectorAll('#thread .msg')]; window.__img = (${lastBot}).querySelector('img'); return window.__mark.length; })()`);
    await sleep(3500);   // several polls
    check('message nodes reused across polls (not rebuilt)', await s.ev(`window.__mark.every(e => e.isConnected)`), 'n=' + n1);
    check('older bubbles not re-animating', await s.ev(`window.__mark.slice(0, -3).every(e => getComputedStyle(e).opacity === '1')`));
    await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000);
  });

  section = 'desktop: queue position';
  await step(s, 'queue', async () => {
    const busy = [];
    for (let i = 0; i < 4; i++) busy.push(await api('/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ messages: [{ role: 'user', content: 'Plan job ' + i }] }) }));
    await s.click('#prompt'); await s.type('Plan one more thing'); await s.key('Enter');
    check('fifth crew job waits in line with its place', await s.waitFor(`(${lastBot}).querySelector('.st').textContent.includes('in line')`, 6000), await s.ev(`(${lastBot}).querySelector('.st').textContent`));
    await s.shot(SHOTS + '/d05_queued.png');
    check('header + tabs stay visible after scrolling (desktop)', await s.ev(`(() => { window.scrollTo(0, document.body.scrollHeight); const r = document.querySelector('header.top').getBoundingClientRect(); return r.top >= -1 && r.bottom > 40; })()`));
    for (const j of busy) await fetch(B + `/jobs/${j.id}/cancel`, { method: 'POST' });
    check('it runs once a slot frees', await s.waitFor(`(${lastBot}).querySelector('.st').textContent.startsWith('The crew is working') || (${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 8000));
    await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000);
  });

  section = 'desktop: failures + retry';
  await step(s, 'fail', async () => {
    await demoSet('crew=fail');
    await s.click('#prompt'); await s.type('Plan a fundraiser'); await s.key('Enter');
    check('crew failure -> "The trail got bumpy"', await s.waitFor(`(${lastBot}).querySelector('.st').textContent.startsWith('The trail got bumpy')`, 8000));
    check('real error text shown (not hidden by playful copy)', (await s.ev(`(${lastBot}).textContent`)).includes('failed on purpose'));
    check('crew error detail sits inside its card', (await s.ev(`(${lastBot}).querySelector('.crew').textContent`)).includes('failed on purpose'));
    check('fox looks surprised', (await s.ev(`(${lastBot}).querySelector('img').src`)).endsWith('surprised.webp'));
    check('Try again button reachable', (await s.box('#thread .msg.bot:last-child  .retry')).hit);
    await s.shot(SHOTS + '/d06_failed.png');
    await demoSet('crew=up');
    await s.click('#thread .msg.bot:last-child  .retry');
    check('Try again succeeds after the fault clears', await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000));
    check('Try again button gone after success', !(await s.ev(`[...(${lastBot}).querySelectorAll('.btn.alt')].some(b => b.textContent === 'Try again' && getComputedStyle(b).display !== 'none')`)));

    await demoSet('crew=down');
    await s.click('#prompt'); await s.type('Plan a picnic'); await s.key('Enter');
    check('crew down -> Scout answers alone, says why', await s.waitFor(`(${lastBot}).textContent.includes('Scout answered alone') && (${lastBot}).textContent.includes("crew isn't ready")`, 8000));
    await s.waitFor(`(${lastBot}).querySelector('.body').textContent.includes('No model ran')`, 8000);
    await demoSet('crew=up&scout=down');
    await s.click('#prompt'); await s.type('hello again'); await s.key('Enter');
    check('Scout off -> crew takes it, says why', await s.waitFor(`(${lastBot}).textContent.includes("Scout's model is off, so the crew took it")`, 8000));
    await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000);
    await demoSet('crew=down&scout=down');
    await s.click('#prompt'); await s.type('anyone there?'); await s.key('Enter');
    check('both down -> clear error + Try again', await s.waitFor(`(${lastBot}).textContent.includes("Scout's own model is off") && [...(${lastBot}).querySelectorAll('.btn')].some(b => b.textContent === 'Try again' && getComputedStyle(b).display !== 'none')`, 5000), await s.ev(`(${lastBot}).textContent`));
    await demoSet('crew=up&scout=up');
    await s.click('#thread .msg.bot:last-child  .retry');
    check('retry works once both are back', await s.waitFor(`(${lastBot}).querySelector('.body').textContent.includes('No model ran')`, 8000));
    await demoSet('scout=fail');
    await s.click('#prompt'); await s.type('quick one'); await s.key('Enter');
    check('Scout failure shows error + retry', await s.waitFor(`(${lastBot}).textContent.includes('failed on purpose')`, 6000));
    await demoSet('scout=up');
  });

  section = 'desktop: reload keeps the conversation';
  await step(s, 'reload', async () => {
    await s.click('#prompt'); await s.type('Plan a long hike'); await s.key('Enter');
    await s.waitFor(`(${lastBot}).querySelector('.st').textContent.startsWith('The crew is working')`, 5000);
    const n = await s.ev(`document.querySelectorAll('#thread .msg').length`);
    await s.nav(B + '/');
    check('all messages restored after reload', (await s.ev(`document.querySelectorAll('#thread .msg').length`)) === n, `${n}`);
    check('in-flight crew job resumes and finishes', await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000));
  });

  section = 'desktop: tabs';
  await step(s, 'tabs', async () => {
    await s.click('nav.tabs button[data-tab=map]');
    check('Map tab shows map + table', await s.ev(visible('svg.map')) && (await s.ev(`document.querySelectorAll('table.regions tbody tr').length`)) === 4);
    check('composer hidden on Map', !(await s.ev(visible('footer.composer'))));
    check('URL remembers tab', (await s.ev('location.hash')) === '#map');
    check('privacy: small camp masked', (await s.ev(txt('table.regions'))).includes('fewer than 3'));
    check('camp rings animate', (await s.ev(`getComputedStyle(document.querySelector('.camp-ring')).animationName`)) === 'camp');
    check('badges show real since-open counts', (await s.ev(txt('.badges'))).includes('Crew solved'));
    await s.shot(SHOTS + '/d07_map.png');
    await s.nav(B + '/#map');
    check('deep link #map opens Map', await s.ev(visible('svg.map')));
    await s.click('nav.tabs button[data-tab=gear]');
    check('Gear shows 4 device cards + host', (await s.ev(`document.querySelectorAll('.gear').length`)) === 5);
    check('eligibility card: host can use crew', (await s.ev(txt('#gearbox'))).includes('You can use the crew'));
    check('verified work shown', (await s.ev(txt('#gearbox'))).includes('Verified work: 951'));
    await s.shot(SHOTS + '/d08_gear.png');
    await s.click('#set-theme');
    check('monochrome applies', (await s.ev('document.documentElement.dataset.theme')) === 'mono');
    check('button label flips', (await s.ev(txt('#set-theme'))) === 'Switch to full color');
    await s.shot(SHOTS + '/d09_gear_mono.png');
    await s.nav(B + '/#gear');
    check('theme persists across reload', (await s.ev('document.documentElement.dataset.theme')) === 'mono');
    await s.click('#set-theme');
    check('back to full color', (await s.ev('document.documentElement.dataset.theme')) === 'frontier');
    await s.click('#set-motion');
    check('calm mode stops animations', (await s.ev(`getComputedStyle(document.querySelector('.gearhead img')).animationName`)) === 'none');
    await s.click('#set-motion');
    check('animations back on', (await s.ev(`getComputedStyle(document.querySelector('.gearhead img')).animationName`)) === 'idle');
    await s.click('#set-newchat');
    check('"Start a new chat" clears chat and returns to Chat', (await s.ev('location.hash')) === '#chat' && (await s.ev(`document.querySelectorAll('#thread .msg').length`)) === 0 && (await s.ev(visible('.hero'))));
    await s.click('nav.tabs button[data-tab=chat]');
    check('Chat tab: composer back', await s.ev(visible('footer.composer')));
  });

  section = 'desktop: keyboard only';
  await step(s, 'kbd', async () => {
    await s.nav(B + '/#chat');
    await s.ev(`document.activeElement && document.activeElement.blur()`);
    const order = [];
    for (let i = 0; i < 8; i++) { await s.key('Tab'); order.push(await s.ev(`(document.activeElement.dataset.tab || document.activeElement.id || document.activeElement.tagName)`)); }
    check('Tab reaches tabs, composer and Send', ['chat', 'map', 'gear', 'prompt'].every((k) => order.includes(k)) && order.includes('BUTTON'), order.join(' > '));
    check('focus ring visible (element or its composer)', await s.ev(`(() => { const a = document.activeElement; const own = getComputedStyle(a).outlineStyle !== 'none'; const f = a.closest('form'); return own || (!!f && getComputedStyle(f).outlineStyle !== 'none'); })()`));
    await s.ev(`document.querySelector('#prompt').focus()`);
    check('message box focus shows a ring', (await s.ev(`getComputedStyle(document.querySelector('form.ask')).outlineStyle`)) !== 'none');
    await s.ev(`document.querySelector('nav.tabs button[data-tab=map]').focus()`); await s.key('Enter');
    check('Enter on a focused tab opens it', (await s.ev('location.hash')) === '#map');
    await s.ev(`showTab('chat')`);
  });

  section = 'desktop: reduced motion (system setting)';
  await step(s, 'rm', async () => {
    await s.media([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
    await s.nav(B + '/');
    check('system reduced-motion stops the fox', (await s.ev(`getComputedStyle(document.querySelector('.hero img')).animationName`)) === 'none');
    await s.media([]);
  });
  check('no console errors on desktop pages (503 = designed "nothing can answer" test)', s.errors.filter((e) => !/503.*\/jobs/.test(e)).length === 0, s.errors.slice(0, 5).join(' | '));
  s.errors.length = 0;

  // ======================================================================
  section = 'not-yet-contributing device (opened by LAN address)';
  await step(s, 'elig', async () => {
    await s.nav(L + '/'); await s.ev('localStorage.clear()'); await s.nav(L + '/');
    await s.click('#prompt'); await s.type('Plan my week'); await s.key('Enter');
    check('deep request -> Scout answers alone, tells them to join', await s.waitFor(`(${lastBot}).textContent.includes('join the crew to use the shared network')`, 6000), await s.ev(`(${lastBot}||{}).textContent`));
    await s.ev(`showTab('gear')`); await sleep(300); await s.ev('refresh()'); await sleep(400);
    check("Gear: can't use crew yet + Join button", (await s.ev(txt('#gearbox'))).includes('can’t use the crew yet') && (await s.box('#gearbox a.btn')).hit);
    await s.shot(SHOTS + '/e01_not_eligible_gear.png');
    await s.ev(`localStorage.setItem('qm_dev', 'demo-dev-4')`); await s.nav(L + '/#gear'); await sleep(600);
    check('joined but no work yet -> waiting message', (await s.ev(txt('#gearbox'))).includes('waiting for your first verified work'));
    check('this device highlighted on its card', (await s.ev(`(document.querySelector('.gear.this')||{}).textContent||''`)).includes('iPhone XR'));
    await s.ev(`localStorage.setItem('qm_dev', 'demo-dev-1')`); await s.nav(L + '/#gear'); await sleep(600);
    check('contributing device -> can use crew', (await s.ev(txt('#gearbox'))).includes('contributing (412'));
    await s.ev(`showTab('chat')`);
    await s.click('#prompt'); await s.type('Plan my month'); await s.key('Enter');
    check('...and its deep request goes to the crew', await s.waitFor(`(${lastBot}).textContent.includes('Scout called the crew')`, 5000));
    await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000);
    const st = await (await fetch(L + '/friends/status?dev=demo-dev-1')).json();
    check('server never sends device ids to pages', !JSON.stringify(st).includes('demo-dev-2'));
  });

  // ======================================================================
  section = 'empty host (nothing connected, no models, no fake data)';
  await step(s, 'empty', async () => {
    await s.nav(E + '/'); await s.ev('localStorage.clear()'); await s.nav(E + '/');
    check('no DEMO banner on real (empty) data', !(await s.ev(visible('.demo'))));
    check('pulse says 0 friends', await s.waitFor(`${txt('#pulse')}.includes('0 friends')`, 5000));
    await s.click('#prompt'); await s.type('hello'); await s.key('Enter');
    check('message explains nothing can answer + Try again', await s.waitFor(`(${lastBot}).textContent.includes("Scout's own model is off") && (${lastBot}).textContent.includes('Try again')`, 5000), await s.ev(`(${lastBot}||{}).textContent`));
    await s.click('nav.tabs button[data-tab=map]');
    check('map: one honest camp, area not set, masked counts', (await s.ev(txt('table.regions'))).includes('Home camp') && (await s.ev(txt('table.regions'))).includes('area not set') && (await s.ev(txt('table.regions'))).includes('fewer than 3'));
    check('map: no demo trail lines', !(await s.ev(`!!document.querySelector('.trail')`)));
    check('map: no orphan "since" label without badges', !(await s.ev(txt('.badges'))).includes('since this camp opened'));
    await s.shot(SHOTS + '/e02_empty_map.png');
    await s.click('nav.tabs button[data-tab=gear]');
    check('gear: "No devices in the crew yet"', (await s.ev(txt('#gearbox'))).includes('No devices in the crew yet'));
    check('gear: models say off/not ready', (await s.ev(txt('#gearbox'))).includes("Scout's own model is off") && (await s.ev(txt('#gearbox'))).includes("crew isn't ready"));
    await s.shot(SHOTS + '/e03_empty_gear.png');
  });
  check('no console errors on empty host (503 = designed "nothing can answer")', s.errors.filter((e) => !/503.*\/jobs/.test(e)).length === 0, s.errors.slice(0, 5).join(' | '));
  s.errors.length = 0;

  // ======================================================================
  section = 'phone (390x844, touch)';
  await s.mobile(true);
  await step(s, 'phone', async () => {
    await s.nav(B + '/'); await s.ev('localStorage.clear()'); await s.nav(B + '/');
    check('no sideways scrolling', await s.ev(`document.scrollingElement.scrollWidth <= innerWidth`), await s.ev('document.scrollingElement.scrollWidth + "/" + innerWidth'));
    check('bottom tab bar visible', await s.ev(`(() => { const r = document.querySelector('nav.tabs').getBoundingClientRect(); return r.bottom >= innerHeight - 2 && r.top > innerHeight - 120; })()`));
    check('composer sits above tab bar (no overlap)', await s.ev(`document.querySelector('form.ask').getBoundingClientRect().bottom <= document.querySelector('nav.tabs').getBoundingClientRect().top + 1`));
    await s.shot(SHOTS + '/p01_welcome.png');
    await s.tap('#prompt'); await s.type('hi'); await s.tap('#ask button[type=submit]');
    check('tap Send works', await s.waitFor(`(${lastBot}||{}).querySelector && (${lastBot}).querySelector('.body').textContent.includes('No model ran')`, 8000));
    await s.tap('#prompt'); await s.type('Plan a 3-day launch'); await s.tap('#ask button[type=submit]');
    check('crew card on phone', await s.waitFor(`(${lastBot}).querySelector('.st').textContent.startsWith('Calling')`, 3000));
    check('crew card fits the screen', await s.ev(`(${lastBot}).querySelector('.crew').getBoundingClientRect().right <= innerWidth`));
    check('Call off tappable', (await s.box('#thread .msg.bot:last-child .band .btn')).hit);
    await s.shot(SHOTS + '/p02_crew.png');
    check('done on phone', await s.waitFor(`(${lastBot}).querySelector('.st').textContent === 'The crew figured it out!'`, 15000));
    check('phone toast is one line and fits the screen', await s.ev(`(() => { const r = document.querySelector('#toast').getBoundingClientRect(); return r.height < 70 && r.left >= 0 && r.right <= innerWidth; })()`), await s.ev(`JSON.stringify(document.querySelector('#toast').getBoundingClientRect())`));
    check('phone toast below the header', await s.ev(`document.querySelector('#toast').getBoundingClientRect().top >= document.querySelector('header.top').getBoundingClientRect().bottom`));
    check('last message not hidden behind composer', await s.ev(`(() => { window.scrollTo(0, document.body.scrollHeight); const m = (${lastBot}).getBoundingClientRect(); return m.bottom <= document.querySelector('form.ask').getBoundingClientRect().top + 2; })()`));
    await s.tap('nav.tabs button[data-tab=map]');
    check('tap Map tab', await s.ev(visible('svg.map')));
    check('toast still clear of the header after changing tabs', !(await s.ev(visible('#toast'))) || await s.ev(`document.querySelector('#toast').getBoundingClientRect().top >= document.querySelector('header.top').getBoundingClientRect().bottom`));
    check('map fits phone width', await s.ev(`document.querySelector('svg.map').getBoundingClientRect().right <= innerWidth`));
    await s.shot(SHOTS + '/p03_map.png');
    await s.tap('nav.tabs button[data-tab=gear]');
    check('tap Gear tab', await s.ev(visible('#gearbox')));
    check('gear bottom content not hidden by tab bar', await s.ev(`(() => { window.scrollTo(0, document.body.scrollHeight); return document.querySelector('#gearbox').getBoundingClientRect().bottom <= document.querySelector('nav.tabs').getBoundingClientRect().top + 2; })()`));
    await s.shot(SHOTS + '/p04_gear.png');
    await s.tap('#set-theme');
    check('tap theme toggle', (await s.ev('document.documentElement.dataset.theme')) === 'mono');
    await s.tap('#set-theme');
    await s.tap('nav.tabs button[data-tab=chat]');
  });
  check('phone: tap targets at least 32px', !(s.smallTargets || []).length, (s.smallTargets || []).join(', '));
  s.smallTargets = [];

  section = 'phone: Join the crew page';
  await step(s, 'join', async () => {
    await s.nav(B + '/worker'); await s.ev('localStorage.clear()'); await s.nav(B + '/worker');
    check('link without invite code: clear message, no join attempt', (await s.ev(txt('#nowline'))).includes('missing its invite code') && !(await s.ev(visible('#consent'))) && (await s.ev(txt('#log'))) === 'idle');
    await s.shot(SHOTS + '/p05a_join_no_token.png');
    await s.nav(B + '/worker?token=demo');
    check('new device sees consent + Join button first', await s.ev(visible('#consent')) && (await s.box('#joinbtn')).hit);
    check('nothing starts before consent', (await s.ev(txt('#log'))) === 'idle');
    check('six steps listed', (await s.ev(`document.querySelectorAll('#steps li').length`)) === 6);
    await s.shot(SHOTS + '/p05_join_consent.png');
    s.dialogText = 'Test Phone';
    await s.tap('#rename');
    check('rename asks for a name and saves it', (await s.waitFor(`localStorage.getItem('qm_name') === 'Test Phone'`, 4000)), s.dialogs.slice(-1)[0] || 'no dialog');
    s.dialogText = null;
    await s.nav(B + '/worker?token=demo');
    await s.tap('#joinbtn');
    check('tapping Join starts the engine (step 1 active)', await s.waitFor(`document.querySelector('#steps li[data-k=connect]').className !== ''`, 4000));
    check('consent hides after joining', !(await s.ev(visible('#consent'))));
    check('device name shown', (await s.ev(txt('#me'))).includes('Test Phone'));
    check('joined device remembered', (await s.ev(`localStorage.getItem('ndc_joined')`)) === '1');
    await sleep(2500);
    await s.shot(SHOTS + '/p06_join_started.png');
    const log = await s.ev(txt('#log'));
    check('engine status lines appear in Details', log !== 'idle' && log.length > 5, log.slice(0, 160));
    const errStep = await s.ev(`!!document.querySelector('#steps li.err')`);
    check('a red step always comes with a plain explanation', !errStep || /Lost touch|hit a problem/.test(await s.ev(txt('#nowline'))), await s.ev(txt('#nowline')));
    await s.tap('#onboard .btn.alt');
    check('Remove saved layers reports back', await s.waitFor(`${txt('#log')}.includes('saved layers')`, 4000));
    await s.nav(B + '/worker?token=demo');
    check('returning device rejoins without asking', !(await s.ev(visible('#consent'))));
    await s.tap('#prompt'); await s.type('hi'); await s.tap('#ask button[type=submit]');
    check('chat works on the Join page too', await s.waitFor(`(${lastBot}||{}).querySelector && (${lastBot}).querySelector('.body').textContent.includes('No model ran')`, 8000));
  });
  check('no console errors on phone pages', s.errors.filter((e) => !/\/ws|WebSocket/.test(e)).length === 0, s.errors.join(' | ').slice(0, 400));
} finally {
  s.close();
  fs.writeFileSync(DIR + '/results.json', JSON.stringify(results, null, 1));
  const fails = results.filter((r) => !r.ok);
  console.log(`\n${results.length - fails.length}/${results.length} passed`);
  for (const f of fails) console.log(`FAIL [${f.section}] ${f.name} :: ${f.detail}`);
}
