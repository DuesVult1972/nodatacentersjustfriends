// The live check (11-28, Butch: "take over testing"): a headless visitor on the REAL site asks Scout
// and the crew through the app's own job routes (what the chat screen uses), checks the answers
// are there and right, and times them. One browser at a time, closed after, light on the host Mac.
//   node scripts/live_check.mjs [site=https://nodatacentersjustfriends.com] [scout|crew|deep|all]
import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir, homedir } from 'node:os';
const SITE = process.argv[2] || 'https://nodatacentersjustfriends.com';
const WHAT = process.argv[3] || 'all';
const TOKEN = readFileSync(homedir() + '/.nodatacentersjustfriends/online/invite_token', 'utf8').trim().slice(0, 100);
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// stale test profiles from runs that were stopped early (11-29: 4 GB piled up in the temp folder)
try { const fs = await import('node:fs'), os = await import('node:os'), path = await import('node:path');
  for (const n of fs.readdirSync(os.tmpdir())) if (/^(live|bench|scout|memtest|slice|edges|q4gpu|offline|pb-chrome|ui-chrome|shot)-/.test(n)) {
    const f = path.join(os.tmpdir(), n); try { if (Date.now() - fs.statSync(f).mtimeMs > 3600e3) fs.rmSync(f, { recursive: true, force: true }); } catch (e) {} } } catch (e) {}
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };

async function browser(fn, { phone = false } = {}) {
  const DBG = 9700 + Math.floor(Math.random() * 90), dir = mkdtempSync(tmpdir() + '/live-');
  const ch = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${dir}`, '--no-first-run', '--enable-unsafe-webgpu', `${SITE}/?token=${encodeURIComponent(TOKEN)}`], { stdio: 'ignore' });
  try {
    let t; for (let i = 0; i < 80; i++) { try { t = (await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json()).find((x) => x.type === 'page'); if (t) break; } catch (e) {} await sleep(250); }
    const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
    let id = 0; const pend = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
    const ev = (expr) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } })); })
      .then((m) => m.result.exceptionDetails ? { error: JSON.stringify(m.result.exceptionDetails).slice(0, 300) } : m.result.result.value);
    if (phone) {
      const send = (method, params) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
      await send('Emulation.setUserAgentOverride', { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.7 Mobile/15E148 Safari/604.1', platform: 'iPhone' });
      await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 3, mobile: true });
      await send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
      await send('Page.reload', {});
      await sleep(3000);
    }
    for (let i = 0; i < 60 && !(await ev('!!window.NDC_APP || !!window.__ndcFetch')); i++) await sleep(500);
    return await fn(ev);
  } finally { ch.kill('SIGKILL'); setTimeout(() => rmSync(dir, { recursive: true, force: true }), 1500); }
}
// ask through the page's /jobs route and poll it like the chat screen does
const job = (body, limitS) => `(async () => {
  const t0 = performance.now(); let first = 0;
  const j = await (await fetch('/jobs', { method: 'POST', body: JSON.stringify(${JSON.stringify(body)}) })).json();
  if (!j.id) return { error: 'no job: ' + JSON.stringify(j) };
  let r = {};
  for (let i = 0; i < ${limitS * 2}; i++) {
    await new Promise((ok) => setTimeout(ok, 500));
    r = await (await fetch('/jobs/' + j.id, { cache: 'no-store' })).json();
    if (r.text && !first) first = performance.now() - t0;
    if (['ready', 'failed', 'cancelled'].includes(r.status)) break;
  }
  return { status: r.status, text: r.text, error: r.error, model: r.model, progress: r.progress, first_s: +(first / 1000).toFixed(1), total_s: +((performance.now() - t0) / 1000).toFixed(1) };
})()`;
const words = (t) => String(t || '').replace(/<think>[\s\S]*?(<\/think>|$)/g, '').trim().split(/\s+/).filter(Boolean).length;

const crews = await (await fetch(`${SITE}/crews`, { headers: { 'X-NDC-Token': TOKEN } })).json();
const ready = (crews.crews || []).find((c) => c.host && c.host.ready);
console.log('crews:', (crews.crews || []).map((c) => `${c.crew} ${c.devices} devices ${c.host && c.host.ready ? 'READY' : 'not ready'} ${(c.host && c.host.phase) || ''}`).join(' | '));
if (WHAT === 'all' || WHAT === 'scout') {
  const r = await browser((ev) => ev(job({ mode: 'light', messages: [{ role: 'user', content: 'What is 2+2? Answer with just the number.' }], max_tokens: 20 }, 240)));
  console.log('   scout:', JSON.stringify(r).slice(0, 300));
  check(r.status === 'ready' && /\b4\b/.test(r.text || '') && /on this device/.test(r.model || ''), `Scout answers on the device (2+2 = 4) in ${r.total_s}s`);
}
if (WHAT === 'all' || WHAT === 'crew') {
  if (!ready) check(false, 'a crew is ready to answer');
  else {
    const r = await browser(async (ev) => { const x = await ev(job({ mode: 'heavy', messages: [{ role: 'user', content: 'In two sentences, why is the sky blue?' }], max_tokens: 80 }, 600));
      return x; });
    const n = words(r.text);
    console.log('   crew:', JSON.stringify(r).slice(0, 400));
    check(r.status === 'ready' && n >= 8 && /scatter|light|wavelength/i.test(r.text || ''), `the crew answers with real words (${n} words, first in ${r.first_s}s, done in ${r.total_s}s, ${(n / Math.max(0.1, r.total_s - r.first_s)).toFixed(1)} words/s)`);
  }
}
if (WHAT === 'link' || WHAT === 'all2') {
  // a pasted link: the site reads the page, the crew answers from it (11-29)
  const r = await browser((ev) => ev(job({ mode: 'heavy', messages: [{ role: 'user', content: 'In two sentences, what does this page say? https://example.com' }], max_tokens: 90 }, 600)));
  console.log('   link:', JSON.stringify({ ...r, text: (r.text || '').slice(0, 200) }));
  check(r.status === 'ready' && /documentation|example/i.test(r.text || ''), `the crew answers from a pasted page (${words(r.text)} words)`);
}
if (WHAT === 'resume' || WHAT === 'all2') {
  // a Deep Brief interrupted by a reload picks up where it left off (11-29)
  const r = await browser(async (ev) => {
    const id = await ev(`(async () => (await (await fetch('/jobs', { method: 'POST', body: JSON.stringify({ mode: 'heavy', split: true, messages: [{ role: 'user', content: 'Plan a relaxing weekend in Chicago.' }] }) })).json()).id)()`);
    for (let i = 0; i < 240; i++) {                // wait until at least one research part is done
      await sleep(5000);
      const saved = await ev(`(() => { try { const j = JSON.parse(localStorage.getItem('ndc_jobs') || '[]').find((x) => x.id === ${JSON.stringify(id)}); return j && j.ckpt && j.ckpt.parts ? j.ckpt.parts.length : 0; } catch (e) { return 0; } })()`);
      if (saved >= 1) break;
    }
    const before = await ev(`(() => { const j = JSON.parse(localStorage.getItem('ndc_jobs') || '[]').find((x) => x.id === ${JSON.stringify(id)}); return j && j.ckpt ? j.ckpt.parts.map((p) => p.title) : []; })()`);
    await Promise.race([ev('location.reload(); true'), sleep(5000)]); await sleep(8000);
    // watch the job after the reload: status, progress, words so far (every 30 s, printed)
    for (let k = 0; k < 60; k++) {
      const snap = await Promise.race([ev(`(async () => { const r = await (await fetch('/jobs/' + ${JSON.stringify(id)}, { cache: 'no-store' })).json();
        const sj = (() => { try { return JSON.parse(localStorage.getItem('ndc_jobs') || '[]').find((x) => x.id === ${JSON.stringify(id)}); } catch (e) { return null; } })();
        return { status: r.status, progress: (r.progress || '').slice(0, 70), words: (r.text || '').split(/\\s+/).filter(Boolean).length, parts: sj && sj.ckpt ? sj.ckpt.parts.length : null, brief_saved: sj && sj.ckpt ? (sj.ckpt.brief || '').length : null,
          log: (window.NDC_LOG || []).filter((e) => /chat_retry|answer_|deep_part/.test(e.event || '')).slice(-3) }; })()`), sleep(20000).then(() => ({ hung: true }))]);
      console.log('   after reload +' + (k * 30) + 's:', JSON.stringify(snap).slice(0, 400));
      if (snap && (snap.status === 'ready' || snap.status === 'failed')) break;
      await sleep(30000);
    }
    const out = await ev(`(async () => { const t0 = performance.now(); let r = {};
      for (let i = 0; i < 1600; i++) { await new Promise((ok) => setTimeout(ok, 1000)); r = await (await fetch('/jobs/' + ${JSON.stringify(id)}, { cache: 'no-store' })).json(); if (['ready', 'failed'].includes(r.status)) break; }
      const sj = (() => { try { return JSON.parse(localStorage.getItem('ndc_jobs') || '[]').find((x) => x.id === ${JSON.stringify(id)}); } catch (e) { return null; } })();
      return { status: r.status, text: r.text || '', words: (r.text || '').split(/\\s+/).filter(Boolean).length, error: r.error, s: Math.round((performance.now() - t0) / 1000),
        parts: sj && sj.ckpt ? sj.ckpt.parts.map((p) => p.title.slice(0, 30) + ' ' + p.text.length) : null, brief_saved: sj && sj.ckpt ? (sj.ckpt.brief || '').length : null,
        log: (window.NDC_LOG || []).filter((e) => /chat_retry|answer_|deep_part|restart/.test(e.event || '')).slice(-12) }; })()`);
    const failed = await ev(`(window.NDC_LOG || []).filter((e) => e.event === 'deep_part_failed')`);
    if (process.env.FULL) console.log('----- FULL BRIEF (after reload) -----\n' + out.text + '\n----- END -----');
    return { before, ...out, text: (out.text || '').slice(0, 160), failed };
  });
  console.log('   resume:', JSON.stringify(r));
  check(r.status === 'ready' && r.words > 100 && r.before.length >= 1, `a Deep Brief interrupted by a reload finishes (${r.before.length} parts kept across the reload, ${r.words} words, ${r.s}s after)`);
}
if (WHAT === 'phone') {
  // a phone's quick question: phones don't run Scout, the crew answers it (11-29: is that fast enough?)
  const r = await browser((ev) => ev(job({ mode: 'light', messages: [{ role: 'user', content: 'Give me three quick tips for better sleep.' }], max_tokens: 120 }, 600)), { phone: true });
  const n = words(r.text);
  console.log('   phone:', JSON.stringify({ ...r, text: (r.text || '').slice(0, 160) }));
  check(r.status === 'ready' && n >= 15, `a phone's quick question is answered (${/on this device/.test(r.model || '') ? 'by Scout on the phone' : 'by the crew'}: ${n} words, first in ${r.first_s}s, done in ${r.total_s}s, model ${r.model})`);
}
if (WHAT === 'why-scout') {
  const r = await browser((ev) => ev(`(async () => {
    const out = { gpu: !!navigator.gpu, ua: navigator.userAgent.slice(0, 60) };
    try { out.info = await (await fetch('/scout/local/info?kind=computer', { cache: 'no-store' })).json(); } catch (e) { out.infoErr = e.message; }
    try { out.prior = localStorage.getItem('qm_scout_local'); } catch (e) {}
    try {
      const m = await import('/shader.js');
      const ad = await navigator.gpu.requestAdapter();
      const dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } });
      out.mem = await m.memorySpike(dev, out.info.need_mb, () => {}); dev.destroy();
      const t0 = performance.now(); const sc = await m.startLocalScout({ info: out.info, say: () => {} }); out.load_s = ((performance.now() - t0) / 1000).toFixed(1);
      let t = ''; await sc.generate([{ role: 'user', content: 'What is 2+2? Answer with just the number.' }], 20, (w) => { t += w; }); out.answer = t;
    } catch (e) { out.err = String(e && (e.stack || e.message) || e).slice(0, 400); }
    return out;
  })()`));
  console.log(JSON.stringify(r, null, 1).slice(0, 1500));
}
if (WHAT === 'deep') {
  const r = await browser((ev) => ev(job({ mode: 'heavy', split: true, messages: [{ role: 'user', content: 'Plan a 2-day trip to Charleston, SC.' }] }, 2400)));
  console.log('   deep brief:', JSON.stringify({ ...r, text: (r.text || '').slice(0, 200) }));
  if (process.env.FULL) console.log('----- FULL BRIEF -----\n' + r.text + '\n----- END -----');
  check(r.status === 'ready' && /## Recommendation/.test(r.text || ''), `Deep Brief finishes with a brief (${words(r.text)} words, ${r.total_s}s)`);
}
console.log(fails ? `${fails} FAILED` : 'LIVE CHECK: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 2000);
