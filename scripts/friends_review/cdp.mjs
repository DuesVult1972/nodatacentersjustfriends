// Minimal Chrome DevTools Protocol driver: real Chrome, real input events.
import { spawn } from 'child_process';
import fs from 'fs';

const CH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function launch({ port = 9400 + Math.floor(Math.random() * 500), w = 1280, h = 900, dir, args = [] }) {
  const prof = fs.mkdtempSync(dir + '/prof-');
  const proc = spawn(CH, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`,
    `--window-size=${w},${h}`, '--hide-scrollbars', '--no-first-run', ...args, 'about:blank'], { stdio: 'ignore' });
  let list;
  for (let i = 0; i < 50; i++) {
    try { list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (list.find((t) => t.type === 'page')) break; } catch (e) {}
    await sleep(200);
  }
  const page = list.find((t) => t.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r) => { ws.onopen = r; });
  let id = 0; const wait = new Map(); const handlers = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && wait.has(msg.id)) { const { res, rej } = wait.get(msg.id); wait.delete(msg.id); msg.error ? rej(new Error(msg.error.message)) : res(msg.result); }
    else if (msg.method) handlers.forEach((h) => h(msg));
  };
  const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; wait.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params })); });
  const s = { send, proc, errors: [], dialogText: null, dialogs: [] };
  handlers.push((m) => {
    if (m.method === 'Runtime.exceptionThrown') s.errors.push('exception: ' + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') s.errors.push('console.error: ' + m.params.args.map((a) => a.value ?? a.description).join(' '));
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error' && !/favicon/.test(m.params.entry.url || '')) s.errors.push('log: ' + m.params.entry.text + ' ' + (m.params.entry.url || ''));
    if (m.method === 'Page.javascriptDialogOpening') {
      s.dialogs.push(m.params.message);
      send('Page.handleJavaScriptDialog', { accept: s.dialogText !== null, promptText: s.dialogText || '' });
    }
  });
  await send('Page.enable'); await send('Runtime.enable'); await send('Log.enable');
  // close = also delete this test profile: each one caches model layers (11-21: a
  // day of tests filled the disk with 12 GB of them)
  s.close = () => { try { ws.close(); } catch (e) {} proc.kill();
    setTimeout(() => { try { fs.rmSync(prof, { recursive: true, force: true }); } catch (e) {} }, 1500); };
  s.ev = async (expr) => {
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error('eval failed: ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text) + ' :: ' + expr.slice(0, 80));
    return r.result.value;
  };
  s.nav = async (url) => {
    const loaded = new Promise((r) => { const h = (m) => { if (m.method === 'Page.loadEventFired') { handlers.splice(handlers.indexOf(h), 1); r(); } }; handlers.push(h); });
    // a hash-only change fires no load event: reload in that case, and never wait forever
    const cur = await s.ev('location.href').catch(() => '');
    if (cur === url) await send('Page.reload', {});                       // same URL: one reload
    else if (cur.split('#')[0] === url.split('#')[0] && cur !== 'about:blank') {
      await s.ev(`location.hash = ${JSON.stringify('#' + (url.split('#')[1] || ''))}`);   // hash only
      await send('Page.reload', {});
    } else await send('Page.navigate', { url });
    await Promise.race([loaded, sleep(8000)]); await sleep(400);
  };
  s.waitFor = async (expr, ms = 8000) => {
    const end = Date.now() + ms;
    while (Date.now() < end) { try { if (await s.ev(expr)) return true; } catch (e) {} await sleep(100); }
    return false;
  };
  // box + hit test: the element under the pointer must be the target (or inside it)
  s.box = (sel) => s.ev(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return null;
    e.scrollIntoView({ block: 'center', inline: 'center' }); const r = e.getBoundingClientRect();
    const x = r.x + r.width / 2, y = r.y + r.height / 2; const at = document.elementFromPoint(x, y);
    return { x, y, w: r.width, h: r.height, visible: r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== 'hidden',
      hit: !!at && (at === e || e.contains(at)), atDesc: at ? (at.tagName + '.' + at.className + '#' + at.id) : 'none' }; })()`);
  s.click = async (sel) => {
    const b = await s.box(sel);
    if (!b) throw new Error('no element ' + sel);
    if (!b.visible) throw new Error('not visible ' + sel);
    if (!b.hit) throw new Error(`covered: ${sel} (pointer lands on ${b.atDesc} at ${Math.round(b.x)},${Math.round(b.y)})`);
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: b.x, y: b.y });
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: b.x, y: b.y, button: 'left', clickCount: 1 });
    await sleep(60);
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: b.x, y: b.y, button: 'left', clickCount: 1 });
    await sleep(150);
    return b;
  };
  s.tap = async (sel) => {
    const b = await s.box(sel);
    if (!b) throw new Error('no element ' + sel);
    if (!b.hit) throw new Error(`covered: ${sel} (finger lands on ${b.atDesc} at ${Math.round(b.x)},${Math.round(b.y)})`);
    if (b.w < 32 || b.h < 32) s.smallTargets = (s.smallTargets || []).concat(`${sel} ${Math.round(b.w)}x${Math.round(b.h)}`);
    await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: b.x, y: b.y }] });
    await sleep(60);
    await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    await sleep(200);
    return b;
  };
  // a finger drag from the element's middle by dx px (iOS-style swipe)
  s.swipe = async (sel, dx) => {
    const b = await s.box(sel);
    if (!b) throw new Error('no element ' + sel);
    await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: b.x, y: b.y }] });
    for (let i = 1; i <= 8; i++) { await sleep(16); await send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x: b.x + dx * i / 8, y: b.y + i * 0.5 }] }); }
    await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    await sleep(300);
    return b;
  };
  s.type = (text) => send('Input.insertText', { text });
  s.key = async (key, mods = 0) => {
    const codes = { Enter: 13, Tab: 9, Escape: 27 };
    const base = { key, code: key, windowsVirtualKeyCode: codes[key], nativeVirtualKeyCode: codes[key], modifiers: mods };
    await send('Input.dispatchKeyEvent', { type: 'rawKeyDown', ...base, ...(key === 'Enter' ? { text: '\r', unmodifiedText: '\r' } : {}) });
    if (key === 'Enter') await send('Input.dispatchKeyEvent', { type: 'char', ...base, text: '\r', unmodifiedText: '\r' });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', ...base });
    await sleep(120);
  };
  s.shot = async (path) => { const r = await send('Page.captureScreenshot', { format: 'png' }); fs.writeFileSync(path, Buffer.from(r.data, 'base64')); };
  s.mobile = async (on) => {
    if (on) {
      await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
      await send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
      await send('Emulation.setUserAgentOverride', { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1' });
    } else {
      await send('Emulation.clearDeviceMetricsOverride');
      await send('Emulation.setTouchEmulationEnabled', { enabled: false });
    }
  };
  s.media = (features) => send('Emulation.setEmulatedMedia', { features });
  return s;
}
export { sleep };
