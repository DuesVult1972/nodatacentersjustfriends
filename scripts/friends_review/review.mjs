// Hands-on review of the Friends app (V3: device check, home, chats + projects,
// prompt-builder, Scout in the corner). Real Chrome, real clicks/taps/keys, phone
// emulation, and the server state behind each step.
//   node review.mjs <out_dir>   (run.sh starts the three DEMO servers it needs)
import { launch, sleep } from './cdp.mjs';
import fs from 'fs';

const DIR = process.argv[2];
const B = 'http://127.0.0.1:8790', E = 'http://127.0.0.1:8791', L = 'http://127.0.0.1:8792';
const SHOTS = DIR + '/shots'; fs.mkdirSync(SHOTS, { recursive: true });
const results = []; let section = '';
const check = (name, ok, detail = '') => { results.push({ section, name, ok: !!ok, detail: String(detail).slice(0, 300) }); console.log(`${ok ? 'PASS' : 'FAIL'} [${section}] ${name}${detail ? ' :: ' + String(detail).slice(0, 300) : ''}`); };
const demoSet = (base, q) => fetch(base + '/demo/set?' + q).then((r) => r.json());
const status = async (base = B) => (await fetch(base + '/friends/status')).json();
const txt = (sel) => `((document.querySelector(${JSON.stringify(sel)})||{}).textContent||'')`;   // parenthesised: callers chain .includes()
const lastBot = `[...document.querySelectorAll('#thread .msg.bot')].pop()`;
const lastUser = `[...document.querySelectorAll('#thread .msg.user')].pop()`;
const lastQ = `[...document.querySelectorAll('#thread .say .q')].pop()`;
const visible = (sel) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).display !== 'none' && !e.closest('[hidden]'); })()`;
const view = `(document.querySelector('main.view:not([hidden])')||{}).id`;
const thread = `document.querySelector('#thread').textContent`;
async function step(name, fn) { try { await fn(); } catch (e) { check(name, false, 'threw: ' + e.message); } }
const DB = (s) => s.ev(`JSON.parse(localStorage.getItem('ndc_db') || '{"chats":{},"projects":{}}')`);

async function fresh(s, url) { await s.nav(url); await s.ev('localStorage.clear()'); await s.nav(url); await sleep(500); }
async function say(s, text, tap) {   // type into the composer and send (click, or tap on phones)
  if (tap) await s.tap('#prompt'); else await s.click('#prompt');
  await s.type(text);
  if (tap) await s.tap('#ask button[type=submit]'); else await s.key('Enter');
}
// tap Contribute (home right away) and wait until the device is online + the hooray is done
async function joinNow(s, tap) {
  if (tap) await s.tap('#joinbtn'); else await s.click('#joinbtn');
  await s.waitFor(`typeof WK !== 'undefined' && (WK.phase === 'online' || WK.phase === 'work')`, 20000);
  await sleep(600);
}
const waitQ = (s, n) => s.waitFor(`(${lastQ}) && [...document.querySelectorAll('#thread .say .step')].pop().textContent.includes('question ${n} of')`, 6000);

const s = await launch({ dir: DIR });
try {
  // =====================================================================================
  section = 'desktop: first visit without an invite link';
  await fresh(s, B + '/');
  check('first visit opens the device check', (await s.ev(view)) === 'v-welcome');
  check('Scout explains it needs the invite link', (await s.ev(txt('#welcomebox h1'))).includes('invite link'));
  check('no Join button without an invite code', !(await s.ev(visible('#joinbtn'))));
  check('section tabs hidden during the check', !(await s.ev(visible('nav.tabs'))));
  check('DEMO banner shows on demo data', await s.ev(visible('.demo')));
  await s.shot(SHOTS + '/d01_welcome_no_token.png');
  await step('look around', async () => {
    await s.click('#wl-look');
    check('"Just look around first" lands on Home', await s.waitFor(`${view} === 'v-home'`, 3000));
    check('Home greeting: gather information', (await s.ev(txt('#v-home h1'))).includes('Let me gather some information about what you want to do today'));
    await s.nav(B + '/');
    check('second visit skips the check and opens Home', (await s.ev(view)) === 'v-home');
  });

  section = 'desktop: contribute my device (DEMO engine)';
  await fresh(s, B + '/?token=demo');
  check('Scout explains: runs on friends, you lend power to use the crew', (await s.ev(txt('#wl-h1'))).includes('runs on friends, not data centers') && (await s.ev(txt('#wl-p'))).includes('lend it a little of this device’s power'));
  check('one big "Contribute my device" button', (await s.ev(txt('#joinbtn'))) === 'Contribute my device' && await s.ev(visible('#joinbtn')));
  check('what it costs is said before anything starts', (await s.ev(txt('#wl-cost'))).includes('few hundred MB'));
  check('steps stay hidden until you contribute', !(await s.ev(visible('#steps'))));
  check('nothing runs before the tap', (await s.ev(txt('#log'))) === 'idle');
  check('"Not now" is a quiet link, not a second button', (await s.ev(`document.querySelector('#wl-look').className`)) === 'link');
  await s.shot(SHOTS + '/d02_welcome.png');
  await step('contribute', async () => {
    await s.click('#joinbtn');
    check('Contribute -> straight to Home, no waiting screen', await s.waitFor(`${view} === 'v-home'`, 2000));
    check('Scout: while I set up your device, tell me what you want to do', (await s.ev(txt('#home-h1'))).includes('While I set up your device'));
    check('setup strip with spinning gears under the header', await s.waitFor(visible('#setup-strip'), 2000) && await s.ev(`!!document.querySelector('#setup-strip .gearspin.on')`));
    check('strip names each real stage', await s.waitFor(`${txt('#strip-t')}.includes('testing speed') || ${txt('#strip-t')}.includes('testing memory') || ${txt('#strip-t')}.includes('joining the camp')`, 6000), await s.ev(txt('#strip-t')));
    // the user types their first prompt while setup runs
    await say(s, 'hi there, who are you?');
    check('a quick question is answered while setup continues', await s.waitFor(`[...document.querySelectorAll('#thread .say .body')].pop() && [...document.querySelectorAll('#thread .say .body')].pop().textContent.includes('No model ran')`, 9000));
    check('...and setup is still going', await s.ev(`WK.phase !== 'online' && WK.phase !== 'work'`), await s.ev('WK.phase'));
    await s.shot(SHOTS + '/d03_setup_while_chatting.png');
    check('strip counts layers as they are proven', await s.waitFor(`${txt('#strip-t')}.includes('of 6 proven')`, 8000), await s.ev(txt('#strip-t')));
    await s.click('#setup-strip');
    check('tapping the strip shows the full checklist', await s.waitFor(`${view} === 'v-welcome' && ${visible('#steps')}`, 2000));
    check('identity shown in stage 1', await s.waitFor(`${txt('#steps li[data-k=identify]')}.includes('Mac · Apple')`, 3000), await s.ev(txt('#steps li[data-k=identify]')));
    check('stage 3 + 4 show the measured numbers', await s.waitFor(`${txt('#steps li[data-k=speed]')}.includes('ms per layer') && ${txt('#steps li[data-k=memory]')}.includes('MB held')`, 4000));
    check('"Not your device?" link to the device check', (await s.ev(`document.querySelector('#identfix').getAttribute('href')`)).startsWith('/probe?token=demo') && await s.ev(visible('#identfix')));
    check('gears spin on the checklist too', await s.ev(`document.querySelector('#wl-gears').classList.contains('on') && ${visible('#wl-gears')}`) || await s.ev(`WK.phase === 'online'`));
    await s.click('#wl-bg');
    check('"Keep going in the background" goes back', await s.waitFor(`${view} === 'v-home'`, 2000));
    await s.click('#homebox .item .open');
    check('the chat is still there', await s.waitFor(`${view} === 'v-chat' && ${thread}.includes('No model ran')`, 2000));
    check('Hooray in the corner when online, chat left alone', await s.waitFor(`${txt('#clip-t')}.includes('Hooray! You’re online and contributing') && ${visible('#clip-b')}`, 15000), await s.ev(txt('#clip-t')));
    check('confetti from the corner Scout', await s.ev(`!!document.querySelector('#clippy .confetti i')`));
    check('still in the chat (no jump to Home)', (await s.ev(view)) === 'v-chat');
    check('strip turns green', await s.ev(`document.querySelector('#setup-strip').className === 'done'`));
    await s.shot(SHOTS + '/d04_corner_hooray.png');
    check('strip goes away by itself', await s.waitFor(`!${visible('#setup-strip')}`, 8000));
    check('header pulse: you\'re helping', (await s.ev(txt('#pulse'))).includes('helping'));
    check('engine lines in Details', (await s.ev(txt('#log'))).includes('connected to coordinator'));
    check('joined remembered', (await s.ev(`localStorage.getItem('ndc_joined')`)) !== null && (await s.ev(`localStorage.getItem('ndc_token')`)) === '"demo"');
    await s.ev(`go('welcome')`); await sleep(300);
    check('the checklist shows all six stages ticked', (await s.ev(`document.querySelectorAll('#steps li.done').length`)) === 6);
    await s.click('#rename'); await s.click('#rename-in'); await s.type('Test Laptop'); await s.key('Enter');
    check('rename inline (no browser pop-up) and saved', (await s.ev(`localStorage.getItem('qm_name')`)) === 'Test Laptop' && s.dialogs.length === 0);
    await s.click('#wl-go');
    check('tabs back', await s.ev(visible('nav.tabs')));
    await s.nav(B + '/?token=demo');
    check('a returning device rejoins quietly (no strip, no second hooray)', !(await s.ev(visible('#setup-strip'))) && !(await s.waitFor(`${txt('#clip-t')}.includes('Hooray')`, 9000)));
  });
  await fresh(s, B + '/?token=demo');
  await joinNow(s);
  await s.ev(`go('home')`); await sleep(300);

  section = 'desktop: device identity, spike test, layer-by-layer';
  await step('identity', async () => {
    await fresh(s, B + '/?token=demo');
    await s.click('#joinbtn'); await s.ev(`go('welcome')`);
    check('a computer is described by what it reports (real GPU name)', await s.waitFor(`${txt('#steps li[data-k=identify]')}.includes('Mac · Apple')`, 6000), await s.ev(txt('#steps li[data-k=identify]')));
    check('all 6 proven, then online', await s.waitFor(`${txt('#steps li[data-k=load]')}.includes('6 of 6 proven') && ${visible('#wl-go')}`, 15000), await s.ev(txt('#steps')));
    await s.shot(SHOTS + '/d02b_proven.png');
  });
  await step('partial', async () => {
    await fresh(s, B + '/?token=demo&demo_partial=3');
    await s.click('#joinbtn'); await s.ev(`go('welcome')`);
    check('a device near its limit stops itself and says why', await s.waitFor(`${txt('#wl-p')}.includes('Stopped before trouble at layer 3')`, 15000), await s.ev(txt('#wl-p')));
    check('...and that it holds 3 layers', (await s.ev(txt('#wl-p'))).includes('holds 3 layers'));
    await s.shot(SHOTS + '/d02c_partial.png');
    check('said once, not repeated under the steps', !(await s.ev(txt('#nowline'))).includes('Stopped before trouble'));
    check('the camp re-plans it at 3 and it finishes', await s.waitFor(`${txt('#steps li[data-k=load]')}.includes('3 of 3 proven') && ${visible('#wl-go')}`, 15000), await s.ev(txt('#steps')));
  });
  await step('probe page', async () => {
    await s.nav(B + '/probe?token=demo');
    check('probe page identifies this device', await s.waitFor(`!${txt('#ph1')}.startsWith('Let me')`, 20000) && (await s.ev(txt('#ph1'))).includes('Mac · Apple'), await s.ev(txt('#ph1')));
    check('GPU timing score measured', /\d/.test(await s.ev(`[...document.querySelectorAll('#facts tr')].find(r => r.textContent.startsWith('GPU timing')).textContent`)));
    await s.click('#memtest');
    check('real memory test runs and frees', await s.waitFor(`${txt('#memout')}.includes('MB held')`, 60000), await s.ev(txt('#memout')));
    await s.click('#model'); await s.ev(`document.querySelector('#model').value=''`); await s.type('Review Mac (headless)');
    await s.click('#savebtn');
    check('saving teaches the host this device', await s.waitFor(`${txt('#saveout')}.includes('Saved')`, 4000) && (await s.ev(txt('#facts'))).includes('confirmed by a person'), await s.ev(txt('#saveout')));
    await s.shot(SHOTS + '/d02d_probe.png');
  });
  await fresh(s, B + '/?token=demo');   // back to a new device on the welcome screen for the next sections
  await joinNow(s); await s.ev(`go('home')`); await sleep(300);

  section = 'desktop: Scout on this device (automatic)';
  await step('local scout', async () => {
    await fresh(s, B + '/?token=demo&demo_local=1');
    await s.click('#joinbtn');
    check('the check decides by itself: Scout can run here', await s.waitFor(`WK.scoutLocal && WK.scoutLocal.ok`, 10000));
    check('Scout says so in the hooray', await s.waitFor(`${txt('#clip-t')}.includes('loading myself onto this device')`, 15000), await s.ev(txt('#clip-t')));
    check('Scout loads on the device after the crew slice', await s.waitFor(`LOCAL.state === 'ready'`, 15000), await s.ev('LOCAL.state + " " + LOCAL.why'));
    await s.waitFor(`${view} === 'v-home'`, 8000);
    const before = (await status()).since.scout_jobs;
    await say(s, 'hi, who are you?');
    check('quick question answered on this device', await s.waitFor(`[...document.querySelectorAll('#thread .say .body')].pop().textContent.includes('typed on this device')`, 8000));
    check('labeled "on this device"', (await s.ev(`[...document.querySelectorAll('#thread .who')].pop().textContent`)).includes('on this device'));
    check('nothing went to the network Scout', (await status()).since.scout_jobs === before);
    await s.click('nav.tabs button[data-tab=gear]');
    check('Gear: Scout runs on this device', await s.waitFor(`${txt('#scout-where')}.includes('Scout runs on this device')`, 3000), await s.ev(txt('#scout-where')));
    await s.click('nav.tabs button[data-tab=home]');
    await say(s, 'Plan a weekend trip for my family');
    check('crew-sized still builds a prompt for the crew', await waitQ(s, 1));
  });
  await step('serves the pool too', async () => {
    await fresh(s, B + '/?token=demo&demo_local=1&demo_pool=1');
    await s.click('#joinbtn');
    check('a device that runs Scout hands the same copy to Scout\'s pool', await s.waitFor(`WK.lines.some((l) => l.includes('the same copy Scout uses here'))`, 25000), await s.ev(`WK.lines.slice(-3).join(' | ')`));
    check('...without loading Scout twice', await s.ev(`LOCAL.state === 'ready'`));
    await s.ev(`go('gear')`); await sleep(400);
    check('Gear: also serves Scout to friends', await s.waitFor(`${txt('#scout-where')}.includes('also serves Scout to friends')`, 3000), await s.ev(txt('#scout-where')));
  });
  await step('network scout', async () => {
    await fresh(s, B + '/?token=demo');
    await joinNow(s);
    check('a device that can\'t: Scout stays on the network, says why', await s.ev(`WK.scoutLocal && !WK.scoutLocal.ok`) && (await s.ev(`LOCAL.state`)) === 'off');
    await s.click('nav.tabs button[data-tab=gear]');
    check('Gear explains why', await s.waitFor(`${txt('#scout-where')}.includes('Scout uses the network: it needs 700 MB')`, 3000), await s.ev(txt('#scout-where')));
  });
  await fresh(s, B + '/?token=demo');
  await joinNow(s); await s.ev(`go('home')`); await sleep(300);

  section = 'desktop: home';
  await step('home', async () => {
    check('no suggestion chips (home kept simple)', (await s.ev(`document.querySelectorAll('#homebox .chip').length`)) === 0);
    check('idle quotes: 20+ documented lines, Gear can turn them off', await s.ev(`QUOTES.length >= 20 && QUOTES.every((q) => q[0] && q[1])`));
    check('quotes include Jefferson’s tree of liberty and Augustine', await s.ev(`QUOTES.some((q) => /tree of liberty/.test(q[0])) && QUOTES.some((q) => /Augustine/.test(q[1]))`));
    check('mint is the default background', (await s.ev(`document.documentElement.dataset.bg`)) === 'mint');
    check('crew card on Home says the crew is ready (demo)', await s.waitFor(`${txt('#crewcard')}.includes('Crew ready')`, 6000), await s.ev(txt('#crewcard')));
    await s.click('#why-btn');
    check('why? opens a bubble with the reasons', await s.ev(visible('#why-pop')) && (await s.ev(txt('#why-pop'))).includes('data centers'));
    await s.click('#homebox');
    check('a tap elsewhere closes the why bubble', await s.waitFor(`document.getElementById('why-pop').hidden`, 1000));
    check('no yellow keep-screen-on bar in the app', !(await s.ev(`[...document.querySelectorAll('button')].some((b) => /keep this screen on/i.test(b.textContent))`)));
    check('Scout gets only the recent part of a long chat (fits 1,024 tokens)', await s.ev(`(() => {
      const long = 'word '.repeat(900);
      const out = scoutContext([{ role: 'user', content: 'plan meals' }, { role: 'assistant', content: long }, { role: 'user', content: 'Actually give me vegan options' }]);
      const n = out.reduce((a, m) => a + m.content.length, 0);
      return n <= 2400 && out.length === 2 && out[0].role === 'assistant' && out[0].content.startsWith('word word') && out[1].content === 'Actually give me vegan options';
    })()`));
    check('composer shows its whole hint', await s.ev(`(() => { const t = document.querySelector('#prompt'); t.value = t.placeholder; const ok = t.scrollHeight <= t.clientHeight + 2; t.value = ''; return ok; })()`));
    check('empty recent-chats note', (await s.ev(txt('#homebox'))).includes('No chats yet'));
    check('Home tab selected', (await s.ev(`document.querySelector('nav.tabs button[data-tab=home]').getAttribute('aria-selected')`)) === 'true');
    await s.click('#ask button[type=submit]');
    check('empty send does nothing', (await s.ev(view)) === 'v-home' && Object.keys((await DB(s)).chats).length === 0);
    await s.shot(SHOTS + '/d05_home.png');
  });
  await step('clippy', async () => {
    await s.click('#clip-x');
    check('× hides Scout\'s bubble', !(await s.ev(visible('#clip-b'))));
    await s.click('#clip-fox');
    check('tapping the corner fox brings a tip', await s.ev(visible('#clip-b')) && (await s.ev(txt('#clip-t'))).length > 20);
    await s.click('#clip-x');
  });

  section = 'desktop: quick question -> Scout answers';
  let chat1 = '';
  await step('quick', async () => {
    await say(s, 'hi there, who are you?');
    check('sending from Home opens a new chat', await s.waitFor(`${view} === 'v-chat' && location.hash.startsWith('#chat/')`, 3000));
    chat1 = await s.ev(`location.hash.slice(6)`);
    check('chat titled from the first message', (await s.ev(txt('#chat-title'))) === 'hi there, who are you?');
    check('user bubble', (await s.ev(`(${lastUser}).textContent`)) === 'hi there, who are you?');
    check('Scout answer streams in a word bubble', await s.waitFor(`(${lastBot}) && (${lastBot}).querySelector('.say .body') && (${lastBot}).querySelector('.say .body').textContent.includes('No model ran')`, 9000));
    check('labeled Scout + model', (await s.ev(`(${lastBot}).querySelector('.who').textContent`)).startsWith('Scout · Qwen3'));
    check('reason shown when done', await s.waitFor(`(${lastBot}).textContent.includes('Scout answered: a quick one')`, 6000));
    check('"Ask the crew instead" offered (host can use the crew)', await s.waitFor(visible('[data-act=ask-crew]'), 3000),
      await s.ev(`JSON.stringify({me: ST && ST.me, crew: ST && ST.crew.available, n: document.querySelectorAll('[data-act=ask-crew]').length, d: [...document.querySelectorAll('[data-act=ask-crew]')].map(e => e.style.display)})`));
    check('no crew card for a quick answer', !(await s.ev(`!!document.querySelector('#thread .crew')`)));
  });
  await step('back home', async () => {
    await s.click('#back-home');
    check('← Home works', await s.waitFor(`${view} === 'v-home'`, 2000));
    check('the chat is in Recent chats', (await s.ev(txt('#homebox .list'))).includes('hi there, who are you?'));
    await s.click('#homebox .item .open');
    check('opening it brings the conversation back', await s.waitFor(`${view} === 'v-chat' && ${thread}.includes('No model ran')`, 3000));
    await s.ev('history.back()'); await sleep(400);
    check('browser Back goes to the previous screen', (await s.ev(view)) === 'v-home');
  });

  section = 'desktop: the prompt-builder';
  let chat2 = '';
  await step('builder', async () => {
    await s.click('#new-btn');
    check('+ New opens an empty chat', await s.waitFor(`${view} === 'v-chat' && ${visible('#chat-empty')}`, 2000));
    chat2 = await s.ev(`location.hash.slice(6)`);
    await say(s, 'Plan a weekend trip for my family');
    check('Scout says it is crew-sized and why', await s.waitFor(`${thread}.includes('crew-sized') && ${thread}.includes('plan')`, 4000));
    check('first time: explains why the queue is worth it', (await s.ev(thread)).includes('one great answer instead of five tries'));
    check('question 1 of 3 with choices', await waitQ(s, 1) && (await s.ev(`document.querySelectorAll('.chips.live .chip').length`)) >= 4);
    check('composer asks for an answer', (await s.ev(`document.querySelector('#prompt').placeholder`)).includes('Answer Scout'));
    await s.shot(SHOTS + '/d06_q1.png');
    await s.click('.chips.live .chip:nth-child(2)');
    check('tapped choice becomes your reply', await s.waitFor(`(${lastUser}).textContent === 'Family'`, 2000));
    check('choice stays highlighted, others locked', await s.ev(`!!document.querySelector('.chip.picked') && document.querySelector('.chip.picked').disabled`));
    check('question 2 follows', await waitQ(s, 2));
    await say(s, 'Next Saturday and Sunday');
    check('typed answers work too', await waitQ(s, 3));
    await s.click('.chips.live .chip:nth-last-child(2)');   // Skip
    check('Skip is a reply', await s.waitFor(`(${lastUser}).textContent === 'Skip'`, 2000));
    check('after 3 questions: the brief', await s.waitFor(`!!document.querySelector('.brief textarea')`, 5000));
    const brief = await s.ev(`document.querySelector('.brief textarea').value`);
    check('brief has the goal + answers', brief.startsWith('Plan a weekend trip for my family') && brief.includes('- Who: Family') && brief.includes('- When: Next Saturday and Sunday'), brief);
    check('skipped question left out of the brief', !brief.includes('Limits'), brief);
    await s.shot(SHOTS + '/d07_brief.png');
    await s.click('.brief textarea'); await s.type('\nWe like hiking.');
    check('brief is editable', (await s.ev(`document.querySelector('.brief textarea').value`)).includes('We like hiking.'));
    await say(s, 'No long drives please');
    check('typing more adds it to the brief', await s.waitFor(`document.querySelector('.brief textarea').value.includes('- Also: No long drives please')`, 2000));
    check('edits survive the update', (await s.ev(`document.querySelector('.brief textarea').value`)).includes('We like hiking.'));
    await s.click('[data-act=send-brief]');
    check('"The crew has got all it needs to know, be back soon!"', await s.waitFor(`${thread}.includes('The crew has got all it needs to know, be back soon!')`, 2000));
    check('"Firing up the crew… I\'ll let you know"', (await s.ev(thread)).includes('Firing up the crew to work on this for you'));
    check('crew card: firing up', await s.waitFor(`!!document.querySelector('.crew .st') && [...document.querySelectorAll('.crew .st')].pop().textContent.length > 0`, 2000), await s.ev(`[...document.querySelectorAll('.crew .st')].pop().textContent`));
    check('progress track: Prompt built ✓', (await s.ev(`document.querySelector('.track li').className`)) === 'done');
    check('"Why the wait?" explainer', (await s.ev(txt('.crew details.why'))).includes('no data center'));
    check('Call off + Ping me while it runs', await s.ev(visible('[data-act=call-off]')) && await s.ev(visible('[data-act=ping]')));
    check('brief locked once sent', await s.ev(`document.querySelector('.brief textarea').readOnly`));
    const st = await status();
    check('host: a crew job is running', st.jobs.heavy.processing + st.jobs.heavy.queued >= 1, JSON.stringify(st.jobs));
    await s.shot(SHOTS + '/d08_crew_running.png');
    check('crew answer arrives', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent === 'The crew figured it out!'`, 30000));
    check('all four track steps done', (await s.ev(`[...document.querySelectorAll('.track')].pop().querySelectorAll('li.done').length`)) === 4);
    check('answer text in the card', (await s.ev(`[...document.querySelectorAll('.crew .body')].pop().textContent`)).includes('demo answer'));
    check('controls gone when done', !(await s.ev(visible('[data-act=call-off]'))));
    const db = await DB(s);
    const job = db.chats[chat2].msgs.find((m) => m.kind === 'crew');
    check('crew got the brief as the prompt', job.messages.slice(-1)[0].content.includes('- Also: No long drives please'), job.messages.slice(-1)[0].content);
    await s.shot(SHOTS + '/d09_crew_done.png');
  });

  section = 'desktop: builder shortcuts';
  await step('enough', async () => {
    await s.click('#chat-new');
    await say(s, 'Compare two phones for me, in depth');
    await waitQ(s, 1);
    check('second time: no long explainer', !(await s.ev(thread)).includes('five tries'));
    await s.click('[data-act=enough]');
    check('"That\'s enough, build it" goes straight to the brief', await s.waitFor(`!!document.querySelector('.brief textarea')`, 4000));
    await s.click('[data-act=start-over]');
    check('Start over scraps it', await s.waitFor(`${thread}.includes('scrapped it')`, 2000) && !(await s.ev(visible('[data-act=send-brief]'))));
    await say(s, 'hello again');
    check('after Start over, chat is normal again', await s.waitFor(`(${lastBot}).textContent.includes('Scout')`, 6000));
  });
  await step('escalate', async () => {
    await s.waitFor(`${visible('[data-act=ask-crew]')}`, 6000);
    await s.click('[data-act=ask-crew]');
    check('"Ask the crew instead" starts the builder on your question', await waitQ(s, 1) && (await s.ev(thread)).includes('you asked for the crew'));
  });
  await step('steer', async () => {
    await s.click('#chat-new');
    await say(s, 'ask the crew what rhymes with orange');
    check('"ask the crew" routes to the builder', await waitQ(s, 1));
    await s.click('#chat-new');
    await say(s, 'just you, Scout: plan a quick snack');
    check('"just you, Scout" keeps it with Scout', await s.waitFor(`(${lastBot}) && (${lastBot}).textContent.includes('Scout answered')`, 8000));
  });

  section = 'desktop: chats + projects';
  await step('projects', async () => {
    await s.click('nav.tabs button[data-tab=chats]');
    check('Chats screen', await s.waitFor(`${view} === 'v-chats'`, 2000));
    check('all chats listed', (await s.ev(`document.querySelectorAll('#chatsbox .item').length`)) >= 5, await s.ev(`document.querySelectorAll('#chatsbox .item').length`));
    await s.click('#chats-newproj');
    await s.click('#chatsbox form.proj input'); await s.type('Garden plans');
    await s.click('#chatsbox form.proj textarea'); await s.type('We live in South Carolina, zone 8a');
    await s.click('#chatsbox form.proj button[type=submit]');
    check('project created', await s.waitFor(`${txt('#chatsbox')}.includes('Garden plans')`, 2000) && Object.values((await DB(s)).projects).length === 1);
    check('project shows it has crew notes', (await s.ev(txt('#chatsbox .proj .head'))).includes('notes for the crew'));
    await s.click('#chatsbox .proj .head .btn:not(.alt)');   // + Chat here
    check('+ Chat here opens a chat in the project', await s.waitFor(`${view} === 'v-chat' && ${txt('#chat-proj')}.includes('Garden plans')`, 2000));
    await say(s, 'Plan my vegetable garden for spring');
    await waitQ(s, 1); await s.click('[data-act=enough]');
    await s.waitFor(`!!document.querySelector('.brief textarea')`, 4000);
    check('project notes go into the brief', (await s.ev(`document.querySelector('.brief textarea').value`)).includes('About this project: We live in South Carolina, zone 8a'));
    await s.click('#chat-new');
    check('+ New chat inside a project stays in it', await s.waitFor(`${txt('#chat-proj')}.includes('Garden plans')`, 2000));
  });
  await step('manage', async () => {
    await s.click('nav.tabs button[data-tab=chats]'); await sleep(300);
    const sel = `#chatsbox .item[data-chat="${chat1}"]`;
    await s.click(`${sel} .more`);
    check('⋯ opens Move / Rename / Delete', await s.waitFor(`document.querySelector('${sel}').classList.contains('opened')`, 1500));
    await s.click(`${sel} .t-move`);
    check('Move lists the projects', await s.waitFor(`!!document.querySelector('${sel} .movebox')`, 1500) && (await s.ev(txt(sel))).includes('Garden plans'));
    await s.click(`${sel} .movebox .chip:nth-child(2)`);
    check('move a chat into a project', (await DB(s)).chats[chat1].project !== null);
    await s.click(`${sel} .more`); await s.click(`${sel} .t-ren`);   // Rename
    await s.ev(`document.querySelector('${sel} input').select()`); await s.type('Hello chat');
    await s.key('Enter');
    check('rename a chat inline', (await DB(s)).chats[chat1].title === 'Hello chat');
    const n0 = Object.keys((await DB(s)).chats).length;
    await s.click(`${sel} .more`); await s.click(`${sel} .t-del`);   // Delete
    check('Delete removes it at once, no pop-up', Object.keys((await DB(s)).chats).length === n0 - 1 && s.dialogs.length === 0);
    check('Undo bar shows, one short line', await s.ev(visible('#undo')) && (await s.ev(txt('#undo span'))) === 'Chat deleted' && (await s.ev(`document.querySelector('#undo').getBoundingClientRect().height`)) < 60);
    await s.click('#chatsbox h2.sec');
    check('a tap anywhere else puts Undo away', await s.waitFor(`document.querySelector('#undo').hidden`, 1000));
    await s.ev(`undoDelete()`);   // nothing to undo once it is put away
    check('nothing comes back after it was put away', Object.keys((await DB(s)).chats).length === n0 - 1);
  });
  await step('manage-undo', async () => {
    const sel = '#chatsbox .item.swipe';
    const n0 = Object.keys((await DB(s)).chats).length;
    await s.click(`${sel} .more`); await s.click(`${sel} .t-del`);
    check('Delete again, then Undo', Object.keys((await DB(s)).chats).length === n0 - 1 && await s.ev(visible('#undo')));
    await s.click('#undo button');
    check('Undo brings it back', Object.keys((await DB(s)).chats).length === n0);
    await s.click('#chatsbox .proj .head .btn.alt');   // Edit project
    await s.ev(`document.querySelector('#chatsbox .proj form input').select()`); await s.type('Garden 2027');
    await s.click('#chatsbox .proj form button[type=submit]');
    check('rename a project', (await s.ev(txt('#chatsbox'))).includes('Garden 2027'));
    check('no stale Scout tip from another screen', !(await s.ev(visible('#clip-b'))));
    await s.shot(SHOTS + '/d10_chats.png');
    const inProj = Object.values((await DB(s)).chats).filter((c) => c.project).length;
    await s.click('#chatsbox .proj .head .btn.alt'); await s.click('#chatsbox .proj form .btn.alt');   // Delete project
    check('deleting a project explains its chats stay', (await s.ev(txt('#chatsbox .proj'))).includes('chats stay'));
    await s.click('#chatsbox .proj .head .btn:not(.alt)');
    const db = await DB(s);
    check('project gone, its chats kept', Object.keys(db.projects).length === 0 && Object.values(db.chats).filter((c) => !c.project).length >= inProj, inProj);
  });

  section = 'desktop: crew answer while you are elsewhere';
  await step('background', async () => {
    await s.click('#new-btn');
    await say(s, 'Write a detailed report on bees');
    await waitQ(s, 1); await s.click('[data-act=enough]');
    await s.waitFor(`!!document.querySelector('[data-act=send-brief]')`, 4000); await s.click('[data-act=send-brief]');
    const cid = await s.ev(`location.hash.slice(6)`);
    await s.click('nav.tabs button[data-tab=chats]');
    check('chat list marks the crew working', await s.waitFor(`${txt('#chatsbox')}.includes('crew working')`, 2000));
    await s.click('nav.tabs button[data-tab=map]');
    check('toast when the answer lands elsewhere', await s.waitFor(`getComputedStyle(document.querySelector('#toast')).display !== 'none'`, 30000));
    check('toast says tap to open', (await s.ev(txt('#toast'))).includes('Tap to open'));
    await s.click('#toast');
    check('tapping the toast opens that chat', await s.waitFor(`location.hash === '#chat/${cid}'`, 2000));
  });
  await step('reload', async () => {
    await s.click('#chat-new');
    await say(s, 'Research the history of maps in depth');
    await waitQ(s, 1); await s.click('[data-act=enough]');
    await s.waitFor(`!!document.querySelector('[data-act=send-brief]')`, 4000); await s.click('[data-act=send-brief]');
    await sleep(1500);
    await s.nav(await s.ev('location.href'));
    check('reload mid-answer: the crew job resumes and finishes', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent === 'The crew figured it out!'`, 30000));
  });
  await step('call off', async () => {
    await s.click('#chat-new');
    await say(s, 'Plan a big party, step by step');
    await waitQ(s, 1); await s.click('[data-act=enough]');
    await s.waitFor(`!!document.querySelector('[data-act=send-brief]')`, 4000); await s.click('[data-act=send-brief]');
    await s.waitFor(`${visible('[data-act=call-off]')}`, 3000); await s.click('[data-act=call-off]');
    check('Call off stops the crew job', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent === 'Called off.'`, 5000));
  });

  section = 'desktop: when things go wrong';
  await step('crew fails', async () => {
    await demoSet(B, 'crew=fail');
    await s.click('#chat-new');
    await say(s, 'Plan a garden party step by step');
    await waitQ(s, 1); await s.click('[data-act=enough]');
    await s.waitFor(`!!document.querySelector('[data-act=send-brief]')`, 4000); await s.click('[data-act=send-brief]');
    check('failed crew job says so, in the card', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent.includes('bumpy')`, 15000));
    check('the real error is shown', (await s.ev(`[...document.querySelectorAll('.crew')].pop().textContent`)).includes('failed on purpose'));
    await demoSet(B, 'crew=up');
    await s.click('#thread .retry:not([style*="none"])');
    check('Try again resends the same brief and works', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent === 'The crew figured it out!'`, 30000));
  });
  await step('crew down', async () => {
    await demoSet(B, 'crew=down');
    await s.click('#chat-new');
    await say(s, 'Plan a road trip itinerary');
    check('crew offline: Scout says so and answers itself', await s.waitFor(`${thread}.includes('isn’t around right now') && !!document.querySelector('#thread .say .body')`, 8000), await s.ev(thread));
    await demoSet(B, 'crew=up');
  });
  await step('scout down', async () => {
    await demoSet(B, 'scout=down');
    await s.click('#chat-new');
    await say(s, 'hi');
    check('Scout model off + quick question: plain explanation', await s.waitFor(`${thread}.includes('can’t answer right now') || ${thread}.includes('crew-sized')`, 6000), await s.ev(thread));
    await demoSet(B, 'scout=up');
  });

  section = 'desktop: not yet in the crew (non-host device)';
  await step('not eligible', async () => {
    await fresh(s, L + '/');
    await s.click('#wl-look');
    await say(s, 'Plan a weekend trip for my family');
    check('crew-sized but not contributing: told why + Join button', await s.waitFor(`${thread}.includes('the crew is for friends who help carry it')`, 6000) && await s.ev(visible('#thread .say .btn.green')));
    check('Scout still answers', await s.waitFor(`[...document.querySelectorAll('#thread .say .body')].pop().textContent.includes('No model ran')`, 9000));
    check('no "Ask the crew instead" when you can\'t use it', !(await s.ev(visible('[data-act=ask-crew]'))));
    await s.click('nav.tabs button[data-tab=gear]');
    check('Gear: you can\'t use the crew yet + Join', await s.waitFor(`${txt('#gearbox')}.includes('can’t use the crew yet') && ${visible('#gear-join')}`, 3000));
    await s.click('#gear-join');
    check('Join goes to the device check', await s.waitFor(`${view} === 'v-welcome'`, 2000));
    await s.shot(SHOTS + '/d11_not_eligible.png');
  });

  section = 'desktop: a brief built while the device is still joining';
  await step('waiting brief', async () => {
    await fresh(s, L + '/?token=demo');
    await s.click('#joinbtn');
    await say(s, 'Plan a weekend trip for my family');
    check('crew-sized while joining: the prompt-builder starts (not "join first")', await waitQ(s, 1), await s.ev(thread));
    await s.click('[data-act=enough]');
    await s.waitFor(visible('[data-act=send-brief]'), 5000);
    const early = await s.ev(`WK.phase !== 'online' && WK.phase !== 'work'`);
    await s.click('[data-act=send-brief]');
    if (early) {
      check('sent before the device is in: "waiting for your device to finish joining"', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent.includes('Waiting for your device')`, 2000));
      check('the track shows "Your device joins"', (await s.ev(txt('.track'))).includes('Your device joins'));
      await s.shot(SHOTS + '/d11b_waiting_brief.png');
    }
    check('...then it goes by itself and the crew answers', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent === 'The crew figured it out!'`, 40000),
      await s.ev(`[...document.querySelectorAll('.crew .st')].pop().textContent`));
    check('Gear: carrying layers counts as contributing', (await (await fetch(L + '/friends/status?dev=demo-dev-4')).json()).me.eligible === false &&
      (await s.ev(`(async () => (await (await fetch('/friends/status?dev=' + devId())).json()).me.eligible)()`)) === true);
  });

  section = 'desktop: Scout\'s pool of devices';
  await step('scout pool', async () => {
    await fresh(s, B + '/?token=demo');
    await joinNow(s); await s.ev(`go('home')`); await sleep(300);
    await demoSet(B, 'pool=up');
    await say(s, 'hi, who are you?');
    check('quick question answered by Scout\'s pool', await s.waitFor(`[...document.querySelectorAll('#thread .say .body')].pop() && [...document.querySelectorAll('#thread .say .body')].pop().textContent.includes('pool of devices answered')`, 9000),
      await s.ev(`([...document.querySelectorAll('#thread .say .body')].pop()||{}).textContent`));
    check('labeled as the pool', (await s.ev(`[...document.querySelectorAll('#thread .who')].pop().textContent`)).includes('pool of devices'));
    await s.click('nav.tabs button[data-tab=gear]');
    check('Gear: Scout runs on a pool of 2 devices (named)', await s.waitFor(`${txt('#scout-net')}.includes('runs on a pool of 2 devices') && ${txt('#scout-net')}.includes('Pixel 7')`, 5000), await s.ev(txt('#scout-net')));
    check('Gear: the pool device card says Scout\'s pool', (await s.ev(txt('#gearbox'))).includes('of Scout’s model (Scout’s pool)'));
    await demoSet(B, 'pool=dropped');
    await s.click('nav.tabs button[data-tab=home]');
    await say(s, 'hello again');
    check('a pool device dropped: the host Mac\'s Scout answers instead', await s.waitFor(`[...document.querySelectorAll('#thread .say .body')].pop().textContent.includes('No model ran to make it')`, 9000),
      await s.ev(`([...document.querySelectorAll('#thread .say .body')].pop()||{}).textContent`));
    await demoSet(B, 'pool=off');
    await s.click('nav.tabs button[data-tab=gear]');
    check('Gear: back to the host Mac', await s.waitFor(`${txt('#scout-net')}.includes('runs on the host Mac')`, 6000), await s.ev(txt('#scout-net')));
  });
  await step('carrying scout', async () => {
    await fresh(s, B + '/?token=demo&demo_pool=1');
    await s.click('#joinbtn');
    check('a device picked for Scout\'s pool says so at the hooray', await s.waitFor(`${txt('#clip-t')}.includes('carries part of me for friends')`, 20000), await s.ev(txt('#clip-t')));
    await s.ev(`go('welcome')`); await sleep(300);
    check('checklist: Scout\'s layers, carrying Scout for others', (await s.ev(txt('#steps'))).includes('Scout’s layers 0–6') && (await s.ev(txt('#steps'))).includes('carrying Scout for others'), await s.ev(txt('#steps')));
  });

  section = 'desktop: the host Mac with nothing connected';
  await step('empty host', async () => {
    await fresh(s, E + '/');
    check('host sees "This Mac is the host"', await s.waitFor(`${txt('#welcomebox h1')}.includes('This Mac is the host')`, 3000));
    check('honest status: crew not ready, Scout off, 0 friends', (await s.ev(txt('#welcomebox'))).includes('0 friend devices') && (await s.ev(txt('#welcomebox'))).includes('off'));
    check('no DEMO banner on real (empty) data', !(await s.ev(visible('.demo'))));
    await s.shot(SHOTS + '/d12_host_empty.png');
    await s.click('#wl-go');
    await say(s, 'hi');
    check('nothing to answer with: Scout explains', await s.waitFor(`${thread}.includes('can’t answer right now')`, 5000), await s.ev(thread));
  });

  section = 'desktop: map, gear, settings, keyboard';
  await step('map gear', async () => {
    await s.nav(B + '/#map'); await sleep(800);
    check('map draws camps + table', await s.waitFor(`document.querySelectorAll('table.regions tbody tr').length === 4`, 4000));
    check('privacy: small camps masked', (await s.ev(txt('table.regions'))).includes('fewer than 3'));
    await s.click('nav.tabs button[data-tab=gear]');
    check('Gear: this device card (rejoined by itself on reload)', await s.waitFor(`${txt('#gearbox')}.includes('This device') && ${visible('#stop-help')}`, 5000));
    check('Gear: devices listed', (await s.ev(`document.querySelectorAll('.gear').length`)) >= 4);
    await s.click('#set-theme');
    check('monochrome theme', (await s.ev(`document.documentElement.dataset.theme`)) === 'mono');
    await s.shot(SHOTS + '/d13_gear_mono.png');
    await s.click('#set-theme');
    await s.click('#set-motion');
    check('calm mode stops animations', (await s.ev(`getComputedStyle(document.querySelector('.pagehead .fox')).animationName`)) === 'none');
    await s.click('#set-motion');
  });
  await step('keyboard', async () => {
    await s.nav(B + '/#home'); await sleep(500);
    await s.ev(`document.querySelector('#prompt').focus()`);
    check('composer shows a focus ring', (await s.ev(`getComputedStyle(document.querySelector('form.ask')).outlineStyle`)) !== 'none');
    await s.type('line one'); await s.key('Enter', 8);
    check('shift+enter = new line, no send', (await s.ev(view)) === 'v-home');
    await s.ev(`document.querySelector('#prompt').value=''`);
    await s.type('keyboard hello'); await s.key('Enter');
    check('Enter sends', await s.waitFor(`${view} === 'v-chat'`, 2000));
  });
  await step('reduced motion', async () => {
    await s.media([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
    await s.nav(B + '/#home'); await sleep(300);
    check('reduced motion respected', (await s.ev(`getComputedStyle(document.querySelector('#v-home .fox')).animationName`)) === 'none');
    await s.media([]);
  });
  check('no console errors (desktop)', s.errors.filter((e) => !/503|\/ws|WebSocket/.test(e)).length === 0, s.errors.join(' | '));
  s.errors.length = 0;

  // =====================================================================================
  section = 'phone: device check (touch)';
  await s.mobile(true);
  await step('phone join', async () => {
    await fresh(s, B + '/?token=demo');
    await s.shot(SHOTS + '/p01_welcome.png');
    await s.tap('#joinbtn');
    check('tap Contribute -> Home with the setup strip', await s.waitFor(`${view} === 'v-home' && ${visible('#setup-strip')}`, 3000));
    await s.shot(SHOTS + '/p02_setup_strip.png');
    check('online by itself: the strip says Hooray, no corner bubble over Home', await s.waitFor(`${txt('#strip-t')}.includes('Hooray')`, 20000) && !(await s.ev(visible('#clip-b'))));
    await s.shot(SHOTS + '/p02b_hooray.png');
    check('strip does not cover the composer or tabs', await s.ev(`(() => { const a = document.querySelector('#setup-strip').getBoundingClientRect(), c = document.querySelector('footer.composer').getBoundingClientRect(); return a.bottom < c.top; })()`));
    check('bottom tab bar on phones', (await s.ev(`getComputedStyle(document.querySelector('nav.tabs')).position`)) === 'fixed');
    await s.shot(SHOTS + '/p03_home.png');
  });
  section = 'phone: builder by touch';
  await step('phone builder', async () => {
    await say(s, 'Plan a weekend trip for my family', true);
    check('question 1 shows', await waitQ(s, 1));
    const qVisible = await s.ev(`(() => { const q = ${lastQ}; const r = q.getBoundingClientRect(); const c = document.querySelector('footer.composer').getBoundingClientRect(); return r.bottom <= c.top + 4; })()`);
    check('the new question is not hidden behind the composer', qVisible);
    check('corner fox stays out of the way in a chat', !(await s.ev(visible('#clippy'))));
    await s.shot(SHOTS + '/p04_q1.png');
    await s.tap('.chips.live .chip'); await waitQ(s, 2);
    await s.tap('.chips.live .chip'); await waitQ(s, 3);
    await s.tap('.chips.live .chip');
    check('brief after 3 taps', await s.waitFor(`!!document.querySelector('[data-act=send-brief]')`, 4000));
    await s.shot(SHOTS + '/p05_brief.png');
    await s.tap('[data-act=send-brief]');
    check('crew card after tapping send', await s.waitFor(`!!document.querySelector('.crew')`, 2000));
    await s.shot(SHOTS + '/p06_crew.png');
    check('crew answer + toast on the phone', await s.waitFor(`[...document.querySelectorAll('.crew .st')].pop().textContent === 'The crew figured it out!'`, 30000));
    await s.waitFor(`getComputedStyle(document.querySelector('#toast')).display !== 'none'`, 2000);
    const tb = await s.ev(`(() => { const t = document.querySelector('#toast').getBoundingClientRect(); return t.right <= innerWidth && t.left >= 0; })()`);
    check('toast fits on screen', tb);
    await s.shot(SHOTS + '/p07_done.png');
  });
  section = 'phone: chats + gear by touch';
  await step('phone chats', async () => {
    await s.tap('nav.tabs button[data-tab=chats]');
    check('chats by tab', await s.waitFor(`${view} === 'v-chats'`, 2000));
    const w = await s.ev(`document.querySelector('#chatsbox .item .open').getBoundingClientRect().width`);
    check('chat titles get the full row width on phones', w > 250, w);
    await s.tap('#chats-newproj');
    await s.tap('#chatsbox form.proj input'); await s.type('Phone project'); await s.tap('#chatsbox form.proj button[type=submit]');
    check('project by touch', await s.waitFor(`${txt('#chatsbox')}.includes('Phone project')`, 2000));
    await s.shot(SHOTS + '/p08_chats.png');
    const row = '#chatsbox .item.swipe';
    await s.swipe(row + ' .face', -220);
    check('swipe left shows Move / Rename / Delete', await s.waitFor(`document.querySelector('${row}').classList.contains('opened')`, 1500));
    check('swipe did not open the chat', (await s.ev(view)) === 'v-chats');
    await s.shot(SHOTS + '/p08b_swipe.png');
    await s.tap(row + ' .more');   // the part of the row still on screen
    check('tapping the row while open just closes it (no chat opens)', !(await s.ev(`document.querySelector('${row}').classList.contains('opened')`)) && (await s.ev(view)) === 'v-chats');
    await s.swipe(row + ' .face', -220); await s.tap(row + ' .t-move');
    check('Move by touch lists projects', await s.waitFor(`${txt('#chatsbox .movebox')}.includes('Phone project')`, 1500));
    await s.tap('#chatsbox .movebox .chip:last-child');   // Cancel
    const nP = Object.keys((await DB(s)).chats).length;
    await s.swipe(row + ' .face', -220); await s.tap(row + ' .t-del');
    check('Delete by touch, with Undo', Object.keys((await DB(s)).chats).length === nP - 1 && await s.ev(visible('#undo')));
    await s.tap('#undo button');
    check('Undo by touch', Object.keys((await DB(s)).chats).length === nP);
    await s.tap('nav.tabs button[data-tab=gear]');
    check('gear by tab', await s.waitFor(`${view} === 'v-gear'`, 2000));
    await s.tap('#set-quotes'); check('quotes off by tap', (await s.ev(`JSON.parse(localStorage.getItem('ndc_quotes'))`)) === false); await s.tap('#set-quotes');
    await s.tap('#set-theme'); check('theme by tap', (await s.ev(`document.documentElement.dataset.theme`)) === 'mono'); await s.tap('#set-theme');
    await s.shot(SHOTS + '/p09_gear.png');
    await s.tap('nav.tabs button[data-tab=home]');
    await s.tap('#home-btn');
    check('logo = Home', (await s.ev(view)) === 'v-home');
  });
  check('phone: every tapped target at least 32px', !(s.smallTargets || []).length, (s.smallTargets || []).join(', '));
  check('no console errors (phone)', s.errors.filter((e) => !/503|\/ws|WebSocket/.test(e)).length === 0, s.errors.join(' | '));
} finally {
  s.close();
  fs.writeFileSync(DIR + '/results.json', JSON.stringify(results, null, 1));
  const fails = results.filter((r) => !r.ok);
  console.log(`\n${results.length - fails.length}/${results.length} passed`);
  for (const f of fails) console.log(`FAIL [${f.section}] ${f.name} :: ${f.detail}`);
}
