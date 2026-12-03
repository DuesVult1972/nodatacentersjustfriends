// The friends app on the page host (11-27): the page loads with no errors, the network starts,
// the app's five requests are answered by the page (status, plan, jobs), Contribute is wired.
// One headless Chrome as a visitor (no graphics work).
//   node scripts/app_ui_test.mjs                 (starts its own local site: Cloudflare's local runner)
//   node scripts/app_ui_test.mjs <site> <invite>  (an already running site)
// 12-02: run with no site it used to load "undefined" and fail 7 checks, which read as a broken app
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ARGS = process.argv.slice(2);
// a site is used only with its invite (run_all passes the test file server and a reference file)
const given = ARGS.length >= 2 && /^https?:/.test(ARGS[0]) && !/[\/.]json$|\//.test(ARGS[1]);
let SITE = given ? ARGS[0] : null, INVITE = given ? ARGS[1] : 'test-invite', site = null, siteDir = null;
if (!SITE) {
  const P = 9400 + Math.floor(Math.random() * 300);
  siteDir = mkdtempSync(tmpdir() + '/ui-site-');
  site = spawn('npx', ['wrangler', 'dev', '--local', '--port', String(P), '--persist-to', siteDir, '--var', 'INVITE:' + INVITE],
               { cwd: new URL('../meet', import.meta.url).pathname, stdio: 'ignore', detached: true });
  SITE = 'http://localhost:' + P;
  let up = false;
  for (let i = 0; i < 120 && !up; i++) { try { up = (await fetch(SITE + '/healthz')).ok; } catch (e) {} if (!up) await new Promise((r) => setTimeout(r, 500)); }
  if (!up) { console.log('FAIL the local site did not start'); try { process.kill(-site.pid, 'SIGKILL'); } catch (e) {} process.exit(1); }
}
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const dir = mkdtempSync(tmpdir() + '/ui-chrome-'), PORT = 9333;
const proc = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${dir}`, '--no-first-run', '--no-default-browser-check', 'about:blank'], { stdio: 'ignore' });
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const done = () => { try { proc.kill('SIGKILL'); } catch (e) {} if (site) { try { process.kill(-site.pid, 'SIGKILL'); } catch (e) {} try { rmSync(siteDir, { recursive: true, force: true }); } catch (e) {} } setTimeout(() => { try { rmSync(dir, { recursive: true, force: true }); } catch (e) {} process.exit(fails ? 1 : 0); }, 800); };
setTimeout(() => { console.log('FAIL: over 3 minutes'); fails++; done(); }, 180000).unref();
try {
  let list;
  for (let i = 0; i < 60; i++) { try { list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); if (list.some((t) => t.type === 'page')) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(list.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pending = new Map(), logs = [];
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
    if (m.method === 'Runtime.exceptionThrown') logs.push('EXC ' + JSON.stringify(m.params.exceptionDetails).slice(0, 400));
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') logs.push('ERR ' + (m.params.args || []).map((a) => a.value ?? a.description).join(' ').slice(0, 300)); };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async (expr) => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
    return r.result && r.result.exceptionDetails ? { error: JSON.stringify(r.result.exceptionDetails).slice(0, 300) } : r.result.result.value; };
  await send('Runtime.enable'); await send('Page.enable');
  await send('Page.navigate', { url: `${SITE}/?token=${INVITE}` });
  let up = false;
  for (let i = 0; i < 120 && !up; i++) { await sleep(500); up = await ev('!!(window.NDC && window.NDC.meet)'); }
  check(up, 'the page loaded and joined the meeting point (as a visitor)');
  check(await ev("!!document.querySelector('#prompt') && !!document.querySelector('#home-btn')"), 'the friends app is on the page (composer, header)');
  const st = await ev("fetch('/friends/status?dev=x').then(r => r.json())");
  console.log('      status:', JSON.stringify(st).slice(0, 220));
  check(st && st.crew && typeof st.crew.available === 'boolean' && st.route && st.me, '/friends/status is answered by the page');
  const plan = await ev("fetch('/scout/plan', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({text:'plan a 5 day trip to Florida'})}).then(r => r.json())");
  console.log('      plan:', JSON.stringify(plan));
  check(plan && plan.do === 'scout' && plan.blocked === 'crew_down', 'Scout/crew routing answered (no crew here, so it says the crew is down)');
  const job = await ev("fetch('/jobs', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({mode:'heavy', messages:[{role:'user',content:'hi'}]})}).then(r => r.json())");
  check(job && job.id && job.status, `a job starts in the page (${job && job.id})`);
  await sleep(3000);
  const poll = await ev(`fetch('/jobs/${job && job.id}').then(r => r.json())`);
  console.log('      job:', JSON.stringify(poll).slice(0, 200));
  check(poll && ['queued', 'processing', 'failed'].includes(poll.status), 'the job can be polled (no crew here: it waits or fails plainly)');
  check(await ev("typeof window.startHelping === 'function' && !!window.NDC_PAGEHOST"), 'Contribute is wired to the page host');
  await ev("go('home'), true"); await sleep(1500);
  check(await ev("!!document.querySelector('#home-join') && document.querySelector('#home-join').offsetParent !== null"), 'home shows "Contribute this device" while the device is not helping');
  if (process.env.SHOT) { const sh = await send('Page.captureScreenshot', { format: 'png' }); (await import('node:fs')).writeFileSync(process.env.SHOT, Buffer.from(sh.result.data, 'base64')); }
  await ev("WK.started = true, true"); await sleep(1500);
  check(await ev("!document.querySelector('#home-join')"), 'the home Contribute strip goes away once the device starts');
  await ev("WK.started = false, true");
  const bad = logs.filter((l) => !/favicon|404|Failed to load resource/.test(l));
  if (bad.length) console.log('      ' + bad.slice(0, 5).join('\n      '));
  check(!bad.length, 'no script errors');
} catch (e) { console.log('FAIL ' + (e.stack || e.message)); fails++; }
console.log(fails ? `${fails} FAILED` : 'FRIENDS APP: ALL PASS');
done();
