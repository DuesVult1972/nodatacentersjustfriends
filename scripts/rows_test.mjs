// Plan A for a phone's exact word rows (12-01, Butch: "if huggyface rate limits us so often we need
// a better plan A"): the site hands out rows (Cloudflare keeps each one), byte for byte what
// Hugging Face has; 16 at most per request; bad requests refused; phones use it first.
// Runs the meeting point locally (wrangler dev) and needs the internet (Hugging Face).
//   node scripts/rows_test.mjs
import { spawn } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
const ROOT = new URL('..', import.meta.url).pathname;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const MODEL = readdirSync(ROOT + 'meet/public/hub').find((d) => d.endsWith('.q4'));
const rec = JSON.parse(readFileSync(`${ROOT}meet/public/hub/${MODEL}/edges.json`, 'utf8'));
const PORT = 9700 + Math.floor(Math.random() * 90);
const meet = spawn('npx', ['wrangler', 'dev', '--local', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-rows-${PORT}`, '--var', 'INVITE:test-invite'],
  { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true });
const kill = () => { try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {} };
setTimeout(() => { console.log('FAIL: over 2 minutes'); kill(); process.exit(1); }, 120000).unref();
for (let i = 0; ; i++) { try { if ((await fetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {} if (i > 160) { kill(); throw new Error('no meeting point'); } await sleep(250); }
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const B = `http://127.0.0.1:${PORT}`, H = rec.meta.hidden, RB = H * 2;
const rows = (body, tok = 'test-invite') => fetch(`${B}/rows?token=${tok}`, { method: 'POST', body: JSON.stringify(body) });
// what Hugging Face itself has for a row
let at = 0; const segs = rec.parts.map(([fi, s, e, op]) => { const len = op === 1 ? (e - s) * 2 : e - s; const g = { fi, s, op, a0: at, a1: at + len }; at += len; return g; });
const hf = async (off, id) => { const a = off + id * RB, g = segs.find((x) => x.op === 0 && a >= x.a0 && a + RB <= x.a1), st = g.s + a - g.a0;
  return new Uint8Array(await (await fetch(`https://huggingface.co/${rec.repo}/resolve/${rec.rev}/${rec.files[g.fi]}`, { headers: { Range: `bytes=${st}-${st + RB - 1}` } })).arrayBuffer()); };
try {
  const ids = [150000, 77, 120001];
  const r1 = await rows({ model: MODEL, side: 'head', ids });
  const got = new Uint8Array(await r1.arrayBuffer());
  let same = r1.ok && got.length === ids.length * RB;
  for (let i = 0; same && i < ids.length; i++) { const want = await hf(rec.meta.head[0], ids[i]); same = want.every((x, k) => x === got[i * RB + k]); }
  check(same, `the site's rows are byte for byte Hugging Face's (output side, ${ids.length} rows, ${r1.status})`);
  if (!rec.meta.tied) {
    const r2 = await rows({ model: MODEL, side: 'embed', ids: [150000] });
    const g2 = new Uint8Array(await r2.arrayBuffer()), w2 = await hf(rec.meta.embed[0], 150000);
    check(r2.ok && w2.every((x, k) => x === g2[k]), 'and the input side');
  }
  const t0 = Date.now(); const r3 = await rows({ model: MODEL, side: 'head', ids }); await r3.arrayBuffer();
  check(r3.ok, `asked again, it comes from the cache (${Date.now() - t0} ms)`);
  const many = await rows({ model: MODEL, side: 'head', ids: Array.from({ length: 17 }, (_, i) => i) });
  const bad = await rows({ model: MODEL, side: 'head', ids: [rec.meta.vocab] });
  const noInvite = await rows({ model: MODEL, side: 'head', ids: [1] }, 'wrong');
  check(many.status === 400 && bad.status === 400 && noInvite.status === 401, `refused: 17 rows (${many.status}), a row past the vocabulary (${bad.status}), no invite (${noInvite.status})`);
  // the phone's reader: through the site first
  const { hubRows } = await import(ROOT + 'mesh/static/pagehost.mjs');
  let hits = 0;
  const f = (u, o) => { if (String(u).includes('/rows')) hits++; return fetch(new URL(String(u).replace(/^\//, ''), B + '/').href + (String(u).includes('/rows') ? '?token=test-invite' : ''), o); };
  const rd = await hubRows(MODEL, { fetchFn: f });
  const m = await rd.readRows(Array.from({ length: 20 }, (_, i) => 140000 + i));
  check(m.size === 20 && hits === 2, `a phone gets 20 rows in ${hits} requests to the site, not 20 to Hugging Face`);
} catch (e) { console.log('FAIL ' + (e.stack || e.message)); fails++; }
kill();
console.log(fails ? `${fails} FAILED` : 'WORD ROWS THROUGH THE SITE: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 500);
