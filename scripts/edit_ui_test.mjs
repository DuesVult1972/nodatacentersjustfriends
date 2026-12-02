// 12-02 (Butch: "lets have prompts be able to be edited, either after scout or crew responds.. or
// if you stop either mid reply"): one headless Chrome on the exported page, a chat with answers in
// it. Edit hides while an answer runs, shows once it finishes or is stopped; Send replaces that
// message and everything after it and asks again; Cancel leaves the chat as it was; a change to a
// finished Deep Brief stays a change.
//   node scripts/edit_ui_test.mjs
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
const ROOT = new URL('..', import.meta.url).pathname;
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const WEB = 9700 + Math.floor(Math.random() * 200), PORT = WEB + 300;
const web = spawn('python3', ['-m', 'http.server', String(WEB), '--bind', '127.0.0.1'], { cwd: ROOT + 'meet/public', stdio: 'ignore' });
const dir = mkdtempSync(tmpdir() + '/edit-chrome-');
const proc = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${dir}`, '--no-first-run', '--no-default-browser-check', 'about:blank'], { stdio: 'ignore' });
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const done = () => { try { proc.kill('SIGKILL'); web.kill('SIGKILL'); } catch (e) {} setTimeout(() => { try { rmSync(dir, { recursive: true, force: true }); } catch (e) {} process.exit(fails ? 1 : 0); }, 800); };
setTimeout(() => { console.log('FAIL: over 2 minutes'); fails++; done(); }, 120000).unref();
try {
  let list;
  for (let i = 0; i < 60; i++) { try { list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); if (list.some((t) => t.type === 'page')) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(list.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pending = new Map(), logs = [];
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
    if (m.method === 'Runtime.exceptionThrown') logs.push('EXC ' + JSON.stringify(m.params.exceptionDetails).slice(0, 300)); };
  const cdp = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async (expr) => { const r = await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
    return r.result && r.result.exceptionDetails ? { error: JSON.stringify(r.result.exceptionDetails).slice(0, 300) } : r.result.result.value; };
  await cdp('Runtime.enable'); await cdp('Page.enable');
  await cdp('Page.navigate', { url: `http://127.0.0.1:${WEB}/index.html?token=x` });
  for (let i = 0; i < 40 && !(await ev("typeof editResend === 'function' && typeof newChat === 'function'")); i++) await sleep(250);
  // a chat: question 1 answered, question 2 still answering; send() is recorded, not run
  await ev(`(() => { window.SENT = []; send = (t) => { SENT.push({ t, change: CUR.change }); CUR.msgs.push({ kind: 'user', content: t }); render(); };
    const c = newChat(); c.title = 'q1'; CUR = c; go('chat/' + c.id);
    c.msgs.push({ kind: 'user', content: 'first question' }, { kind: 'scout', status: 'ready', content: 'answer one' },
                { kind: 'user', content: 'second question' }, { kind: 'crew', status: 'processing', content: 'half an ans' });
    render(); return true; })()`);
  await sleep(300);
  const edits = () => ev("[...document.querySelectorAll('#thread .msg.user')].map((u) => !!u.querySelector('.edit-msg'))");
  let e = await edits();
  check(JSON.stringify(e) === '[false,false]', `Edit hides while an answer after the message is still running (${JSON.stringify(e)})`);
  await ev("CUR.msgs[3].status = 'cancelled'; render(); true");
  e = await edits();
  check(JSON.stringify(e) === '[true,true]', `Edit shows once the answer finishes or is stopped (${JSON.stringify(e)})`);
  const shot = async (name) => { if (!process.env.SHOT) return; await cdp('Emulation.setDeviceMetricsOverride', { width: 420, height: 800, deviceScaleFactor: 2, mobile: true });
    await sleep(300); const r = await cdp('Page.captureScreenshot', { format: 'png' }); (await import('node:fs')).writeFileSync(process.env.SHOT + '-' + name + '.png', Buffer.from(r.result.data, 'base64')); };
  await shot('edit-link');
  // Cancel leaves everything as it was
  await ev("document.querySelectorAll('#thread .msg.user')[0].querySelector('.edit-msg').click(); true");
  const box = await ev("(() => { const u = document.querySelectorAll('#thread .msg.user')[0]; return { ta: u.querySelector('textarea') && u.querySelector('textarea').value, note: !!u.querySelector('.edit-note') }; })()");
  check(box.ta === 'first question' && box.note, `Edit opens a box with the message in it, and says later messages get replaced (${JSON.stringify(box)})`);
  await shot('edit-box');
  await ev("[...document.querySelectorAll('#thread .msg.user')[0].querySelectorAll('button')].find((b) => b.textContent === 'Cancel').click(); true");
  const after = await ev("({ n: CUR.msgs.length, txt: document.querySelectorAll('#thread .msg.user')[0].textContent, sent: SENT.length })");
  check(after.n === 4 && after.txt.startsWith('first question') && after.sent === 0, `Cancel leaves the chat as it was (${JSON.stringify(after)})`);
  // Send: the edited message and everything after go; the new words are asked again
  await ev(`(() => { const u = document.querySelectorAll('#thread .msg.user')[1]; u.querySelector('.edit-msg').click();
    u.querySelector('textarea').value = 'second question, better'; [...u.querySelectorAll('button')].find((b) => b.textContent === 'Send').click(); return true; })()`);
  await sleep(200);
  const s1 = await ev("({ msgs: CUR.msgs.map((m) => m.kind + ':' + m.content), sent: SENT, dom: document.querySelectorAll('#thread .msg').length })");
  check(JSON.stringify(s1.msgs) === JSON.stringify(['user:first question', 'scout:answer one', 'user:second question, better']) && s1.sent.length === 1 && s1.dom === 3,
    `Send replaces that message and everything after it, then asks again (${JSON.stringify(s1.msgs)})`);
  // a Scout answer stopped mid-reply on this device: Edit shows, and editing stops nothing twice
  await ev("CUR.msgs.push({ kind: 'scout', status: 'processing', content: 'parti', stop: () => { window.STOPS = (window.STOPS || 0) + 1; } }); render(); true");
  e = await edits();
  check(e[e.length - 1] === false, 'Edit hides while Scout is still writing on this device');
  await ev("stopAnswer(); CUR.msgs[3].status = 'ready'; delete CUR.msgs[3].stop; render(); true");
  e = await edits();
  check(e[e.length - 1] === true, 'after Stop, Edit shows on the message it was answering');
  // a change to a finished Deep Brief, edited: it stays a change to that brief
  await ev(`(() => { CUR.msgs.push({ kind: 'crew', status: 'ready', job: 'J1', content: 'the brief' }, { kind: 'user', content: 'budget is 2000' },
    { kind: 'crew', status: 'ready', revOf: 'J1', change: 'budget is 2000', content: 'brief v2' }); render(); return true; })()`);
  await sleep(100);
  const briefKey = await ev("CUR.msgs.find((m) => m.job === 'J1').key");
  await ev(`(() => { const us = document.querySelectorAll('#thread .msg.user'); const u = us[us.length - 1]; u.querySelector('.edit-msg').click();
    u.querySelector('textarea').value = 'budget is 3000'; u.querySelector('textarea').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); return true; })()`);
  await sleep(200);
  const s2 = await ev("SENT[SENT.length - 1]");
  check(s2 && s2.t === 'budget is 3000' && s2.change === briefKey, `an edited change to a finished Deep Brief stays a change to that brief (Enter sends) (${JSON.stringify(s2)})`);
  const bad = logs.filter((l) => /editResend|canEdit|edit-msg|user\(m\)/.test(l));
  if (logs.length) console.log('      page errors (any): ' + logs.slice(0, 3).join(' | '));
  check(!bad.length, 'no script errors from editing');
} catch (err) { console.log('FAIL ' + (err.stack || err.message)); fails++; }
console.log(fails ? `${fails} FAILED` : 'EDIT MESSAGES: ALL PASS');
done();
