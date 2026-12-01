// The live crew's speed with 1, 2 and 4 questions at once (11-29: the reproducible benchmark for
// the page host; the old one measured the retired Python host). One headless visitor sends N
// questions at once through the app's own job routes and counts the words that come back.
//   node scripts/bench_live.mjs [site] [1,2,4]
import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir, homedir } from 'node:os';
const SITE = process.argv[2] || 'https://nodatacentersjustfriends.com';
const NS = (process.argv[3] || '1,2,4').split(',').map(Number);
const TOKEN = readFileSync(homedir() + '/.nodatacentersjustfriends/online/invite_token', 'utf8').trim().slice(0, 100);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// stale test profiles from runs that were stopped early (11-29: 4 GB piled up in the temp folder)
try { const fs = await import('node:fs'), os = await import('node:os'), path = await import('node:path');
  for (const n of fs.readdirSync(os.tmpdir())) if (/^(live|bench|scout|memtest|slice|edges|q4gpu|offline|pb-chrome|ui-chrome|shot)-/.test(n)) {
    const f = path.join(os.tmpdir(), n); try { if (Date.now() - fs.statSync(f).mtimeMs > 3600e3) fs.rmSync(f, { recursive: true, force: true }); } catch (e) {} } } catch (e) {}
const DBG = 9750 + Math.floor(Math.random() * 40), dir = mkdtempSync(tmpdir() + '/bench-');
const ch = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `${SITE}/?token=${encodeURIComponent(TOKEN)}`], { stdio: 'ignore' });
const Qs = ['Explain how a rainbow forms.', 'Why do cats purr?', 'How does a refrigerator keep food cold?', 'What causes the seasons on Earth?'];
try {
  let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
  let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
    .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 300) } : m.result.result.value);
  await sleep(4000);
  const run = (n, warm) => ev(`(async () => {
    const one = async (q) => {
      const j = await (await fetch('/jobs', { method: 'POST', body: JSON.stringify({ mode: 'heavy', messages: [{ role: 'user', content: q }], max_tokens: 120 }) })).json();
      let r = {}, first = 0; const t0 = performance.now();
      for (let i = 0; i < 1800; i++) { await new Promise((ok) => setTimeout(ok, 250)); r = await (await fetch('/jobs/' + j.id, { cache: 'no-store' })).json();
        if (r.text && !first) first = performance.now(); if (['ready', 'failed', 'cancelled'].includes(r.status)) break; }
      return { words: (r.text || '').trim().split(/\\s+/).filter(Boolean).length, first, end: performance.now(), t0, status: r.status };
    };
    const qs = ${JSON.stringify(Qs)}.slice(0, ${n});
    const rs = await Promise.all(qs.map(one));
    const start = Math.min(...rs.map((r) => r.first || r.end)), end = Math.max(...rs.map((r) => r.end));
    const words = rs.reduce((a, r) => a + r.words, 0);
    return { n: ${n}, words, ok: rs.every((r) => r.status === 'ready' && r.words > 10), seconds: +((end - start) / 1000).toFixed(1), words_per_s: +(words / ((end - start) / 1000)).toFixed(2) };
  })()`);
  console.log('warming up (the first question loads what a visitor needs to ask privately)…');
  const w = await run(1); console.log('warm-up:', JSON.stringify(w));
  // 11-30: GROUPS=0,2,4 runs each group size (the page's questions' words sent together) side by side
  for (const g of (process.env.GROUPS || '').split(',').filter((x) => x !== '').concat(process.env.GROUPS ? [] : [null])) {
    if (g !== null) { await ev(`localStorage.setItem('ndc_group', '${+g}'), true`); console.log(`-- words sent together: ${+g < 2 ? 'off' : 'groups of ' + g}`); }
    for (const n of NS) { const r = await run(n); console.log(`${n} at once: ${r.words_per_s} words/s in total (${r.words} words, ${r.seconds} s)${r.ok ? '' : '  SOME FAILED'}`); }
  }
  if (process.env.GROUPS) await ev(`localStorage.removeItem('ndc_group'), true`);
} finally { ch.kill('SIGKILL'); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1500); }
setTimeout(() => process.exit(0), 2000);
