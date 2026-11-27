// Many crews per model (11-27, checklist "Scaling"): the directory fills a crew to the model's
// memory need + headroom, then starts another copy; visitors go to the least busy ready crew;
// two crews left short of memory merge into one that can run.
//   node scripts/crews_test.mjs
import { spawn } from 'node:child_process';
const ROOT = new URL('..', import.meta.url).pathname;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const { MeetClient } = await import(ROOT + 'mesh/static/meetclient.mjs');
const PORT = 9400 + Math.floor(Math.random() * 300);
const meet = spawn('npx', ['wrangler', 'dev', '--local', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-crews-${PORT}`,
  '--var', 'GATHER_MS:300', '--var', 'TICK_MS:250', '--var', 'REPORT_MS:500', '--var', 'NEED_MB:1000', '--var', 'SHORT_MS:3000',
  '--var', 'STALE_MS:5000', '--var', 'HOLD_MS:600000', '--var', 'FILES_ORIGIN:'], { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true });
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
const kill = () => { try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {} };
setTimeout(() => { console.log('FAIL: over 3 minutes'); kill(); process.exit(1); }, 180000).unref();
for (let i = 0; ; i++) {
  try { if ((await fetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {}
  if (i > 160) { console.log(mlog.slice(-1500)); kill(); throw new Error('meeting point did not start'); }
  await sleep(250);
}
const BASE = `http://127.0.0.1:${PORT}`, TOK = 'token=nodatacentersjustfriends';
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const pages = {};
async function join(dev, role, mem, score) {
  const r = await (await fetch(`${BASE}/crew?${TOK}&dev=${dev}&role=${role}&mem=${mem}`)).json();
  const p = { dev, crew: r.crew, why: r.why, moves: [] };
  p.m = new MeetClient({ url: `ws://127.0.0.1:${PORT}/meet?${TOK}`, dev, code: '', name: dev, score, crew: r.crew, role, mem });
  p.m.onMove = (m) => p.moves.push(m.crew);
  p.m.onReload = () => {};
  await p.m.ready;
  pages[dev] = p;
  return p;
}
const crews = async () => (await (await fetch(`${BASE}/crews?${TOK}`)).json()).crews;
try {
  const a = await join('devone1', 'device', 700, 10);
  const b = await join('devtwo2', 'device', 700, 5);
  const c = await join('devthree', 'device', 700, 10);
  const d = await join('devfour4', 'device', 700, 5);
  console.log('     ', [a, b, c, d].map((p) => `${p.dev}->${p.crew} (${p.why})`).join('; '));
  check(a.crew === b.crew && c.crew === d.crew && a.crew !== c.crew, 'four devices, model needs 1000 MB (+25%): two crews of two');
  await sleep(2500);
  check(a.m.isHost && c.m.isHost, 'each crew elected its own host');
  // hosts say their crews answer; crew A is busier
  const beat = setInterval(() => { a.m.status({ ready: true, inFlight: 3 }); c.m.status({ ready: true, inFlight: 0 }); }, 300);
  await sleep(1500);
  const v1 = await join('visitor1', 'visitor', 0, 0);
  check(v1.crew === c.crew, `a visitor goes to the less busy ready crew (${v1.crew})`);
  let list = await crews();
  console.log('     ', JSON.stringify(list.map((x) => [x.crew, x.devices, x.visitors, x.mem_mb, x.host && x.host.ready])));
  check(list.length === 2 && list.every((x) => x.devices === 2 && x.mem_mb === 1400), 'the directory sees both crews, 1400 MB each');
  clearInterval(beat);
  // a device leaves each crew: both short (700 < 1000) -> after SHORT_MS one merges into the other
  b.m.close(); d.m.close();
  for (let i = 0; i < 60 && !a.moves.length && !c.moves.length; i++) await sleep(250);
  const mover = a.moves.length ? a : c.moves.length ? c : null;
  check(!!mover, `two half crews merge: ${mover ? `${mover.dev} told to move to ${mover.moves[0]}` : 'no move'}`);
  if (mover) {
    mover.m.close();
    const again = await join(mover.dev + 'x', 'device', 700, 1);   // rejoins (as the page would)
    const r2 = await (await fetch(`${BASE}/crew?${TOK}&dev=${mover.dev}&role=device&mem=700`)).json();
    check(r2.crew === mover.moves[0], `the moved device is placed in ${r2.crew} (pending)`);
    again.m.close();
  }
} catch (e) { console.log('FAIL ' + (e.stack || e.message)); fails++; }
for (const p of Object.values(pages)) { try { p.m.close(); } catch (e) {} }
kill();
console.log(fails ? `${fails} FAILED` : 'CREWS: ALL PASS');
process.exit(fails ? 1 : 0);
