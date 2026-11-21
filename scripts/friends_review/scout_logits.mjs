// Device-side scores for Scout's first word (parity with scripts/scout_parity.py --logits)
import { launch } from './cdp.mjs';
import fs from 'fs';
const DIR = process.argv[2], H = 'http://127.0.0.1:8800', Q = process.argv[3] || 'Name three colors of the rainbow.';
const s = await launch({ dir: DIR });
setTimeout(() => { console.log('TIMEOUT'); s.close(); process.exit(2); }, 180000);
try {
  await s.nav(H + '/?token=e2e');
  const out = await s.ev(`(async () => {
    const mod = await import('/shader.js'); const tm = await import('/scout/tokenizer.js');
    const info = await (await fetch('/scout/local/info')).json();
    const sc = await mod.startLocalScout({ info, say: () => {} });
    const ids = sc.tokenizer.encode(tm.chatPrompt([{ role: 'user', content: ${JSON.stringify(Q)} }]));
    sc.engine.reset();
    for (let i = 0; i < ids.length - 1; i++) await sc.engine.step(ids[i], i, false);
    const next = await sc.engine.step(ids[ids.length - 1], ids.length - 1, true);
    const lg = await sc.engine.lastLogits();
    // single-step check: the same first token with NO prefill (position 0 only)
    sc.engine.reset();
    const solo = await sc.engine.step(ids[0], 0, true);
    const lg0 = await sc.engine.lastLogits();
    const b64 = (f) => { const u = new Uint8Array(f.buffer); let t = ''; for (let i = 0; i < u.length; i += 0x8000) t += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(t); };
    return { ids, next, logits: b64(lg), solo, logits0: b64(lg0) };
  })()`);
  fs.writeFileSync(DIR + '/device_logits.json', JSON.stringify(out));
  console.log('device ids', out.ids.length, 'next', out.next, 'solo', out.solo);
} finally { s.close(); }
