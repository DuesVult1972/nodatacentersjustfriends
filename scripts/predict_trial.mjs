// Deep Brief prediction trial (11-30, Butch: "work on the prediction part.. that will be tricky"):
// asks the LIVE crew to predict the follow-up questions a person will ask next, with each prompt
// variant, on a set of real-style requests, and prints them side by side for judging. Nothing on
// the site changes: these go through the app's plain crew route as ordinary questions.
// One headless visitor, closed after (light on the host Mac).
//   node scripts/predict_trial.mjs [site] [variant,...]
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir, homedir } from 'node:os';
const SITE = process.argv[2] || 'https://nodatacentersjustfriends.com';
const TOKEN = readFileSync(homedir() + '/.nodatacentersjustfriends/online/invite_token', 'utf8').trim().slice(0, 100);
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const RP = '\n<<reply starts>>';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const REQUESTS = [
  'Plan a relaxing weekend in Chicago for two, we like hiking and good food',
  'Should I lease or buy my next car? I drive about 15k miles a year',
  'How do I start selling my homemade candles online?',
  'My 6 year old has trouble falling asleep. What can we try?',
  'Help me prepare for a job interview for a project manager role',
];
const VARIANTS = {
  // the person's own next questions, after a direct answer
  next_q: (r) => `Someone asked: "${r}"\nImagine they just got a good, direct answer. What are the 3 follow-up questions they would most likely ask next, most likely first? Write each the way they would type it, about their own situation.${RP}Their likely next questions:\n1.`,
  // an expert who has answered this many times
  expert: (r) => `You're an expert who has helped hundreds of people with requests like this one: "${r}"\nOnce people get the answer, what 3 questions do they almost always ask next? Most common first. Write each as the person would ask it.${RP}The questions people ask next:\n1.`,
};
const pick = (process.argv[3] || Object.keys(VARIANTS).join(',')).split(',');
const DBG = 9600 + Math.floor(Math.random() * 90), dir = mkdtempSync(tmpdir() + '/live-');
const ch = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `${SITE}/?token=${encodeURIComponent(TOKEN)}`], { stdio: 'ignore' });
const out = [];
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 300) } : m.result.result.value);
  for (let i = 0; i < 60 && !(await ev('!!window.NDC_APP || !!window.__ndcFetch')); i++) await sleep(500);
  const ask = (content) => ev(`(async () => {
    const t0 = performance.now();
    const j = await (await fetch('/jobs', { method: 'POST', body: JSON.stringify({ mode: 'heavy', max_tokens: 160, messages: [{ role: 'user', content: ${JSON.stringify(content)} }] }) })).json();
    let r = {};
    for (let i = 0; i < 900; i++) { await new Promise((ok) => setTimeout(ok, 500)); r = await (await fetch('/jobs/' + j.id, { cache: 'no-store' })).json(); if (['ready', 'failed', 'cancelled'].includes(r.status)) break; }
    return { status: r.status, text: r.text, error: r.error, s: +((performance.now() - t0) / 1000).toFixed(1) };
  })()`);
  // all requests of one variant at once (the crew answers up to 4 together)
  for (const v of pick) {
    const res = await Promise.all(REQUESTS.map((r) => ask(VARIANTS[v](r))));
    res.forEach((x, i) => {
      out.push({ variant: v, request: REQUESTS[i], ...x });
      console.log(`\n[${v}] ${REQUESTS[i]}  (${x.status}, ${x.s}s)\n1.${String(x.text || x.error || '').trim()}`);
    });
  }
  ws.close();
} finally { ch.kill('SIGKILL'); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1500); }
writeFileSync('/tmp/ph-host/predict_trial.json', JSON.stringify(out, null, 1));
setTimeout(() => process.exit(0), 2000);
