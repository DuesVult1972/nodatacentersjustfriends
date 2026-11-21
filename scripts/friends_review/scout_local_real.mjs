// REAL test of Scout running on a device (ask Butch first: loads Qwen3-0.6B).
// A headless Chrome tab loads Scout's whole small model + input/output layers on
// this Mac's GPU and answers by itself; run_scout_local.sh then checks the words
// against a float32 reference built from the same 4-bit weights.
import { launch, sleep } from './cdp.mjs';
import fs from 'fs';
const DIR = process.argv[2], H = 'http://127.0.0.1:8800';
const res = []; const check = (n, ok, d = '') => { res.push({ n, ok: !!ok, d: String(d).slice(0, 400) }); console.log(`${ok ? 'PASS' : 'FAIL'} ${n}${d ? ' :: ' + String(d).slice(0, 400) : ''}`); };
const QUESTION = [{ role: 'user', content: 'Name three colors of the rainbow.' }];
const s = await launch({ dir: DIR });
try {
  await s.nav(H + '/?token=e2e');
  const info = await (await fetch(H + '/scout/local/info')).json();
  check('host offers Scout for devices', info.available, JSON.stringify(info));
  const out = await s.ev(`(async () => {
    const mod = await import('/shader.js');
    const info = await (await fetch('/scout/local/info')).json();
    const t0 = performance.now();
    const lines = [];
    const scout = await mod.startLocalScout({ info, say: (m) => lines.push(m) });
    const loadMs = performance.now() - t0;
    let text = ''; const t1 = performance.now();
    const n = await scout.generate(${JSON.stringify(QUESTION)}, 40, (p) => { text += p; });
    return { loadMs, genMs: performance.now() - t1, n, text, msPerToken: scout.msPerToken, lines: lines.slice(-6) };
  })()`);
  console.log('DEVICE SCOUT:', JSON.stringify(out));
  check('Scout loads on the device', out.n > 0, `${Math.round(out.loadMs)} ms to load`);
  check('answers with real words', out.text.trim().length > 10, out.text);
  check('speed measured', out.msPerToken > 0, `${out.msPerToken.toFixed(1)} ms per word`);
  // the reference (same 4-bit weights, float32 on the CPU) is compared by run_scout_local.sh
  fs.writeFileSync(DIR + '/device_text.txt', out.text);
  check('no console errors', s.errors.length === 0, s.errors.join(' | '));
} finally {
  s.close();
  fs.writeFileSync(DIR + '/scout_local_results.json', JSON.stringify(res, null, 1));
  console.log(`\n${res.filter((r) => r.ok).length}/${res.length} passed`);
}
