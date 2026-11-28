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
  '--var', 'GATHER_MS:300', '--var', 'TICK_MS:250', '--var', 'REPORT_MS:500', '--var', 'CREWS_CACHE_S:0', '--var', 'NEED_MB:1000', '--var', 'SHORT_MS:3000',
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
  // 11-27: while no crew answers, everyone pools into one; the first crew answers before more join
  const early = await (await fetch(`${BASE}/crew?${TOK}&dev=earlyone&role=device&mem=700`)).json();
  check(early.crew === a.crew, `while no crew answers yet, a newcomer joins it even though it looks full (${early.why})`);
  await sleep(1500);
  const firstUp = setInterval(() => a.m.status({ ready: true, inFlight: 0 }), 300);
  await sleep(1500);
  const c = await join('devthree', 'device', 700, 10);
  const d = await join('devfour4', 'device', 700, 5);
  clearInterval(firstUp);
  console.log('     ', [a, b, c, d].map((p) => `${p.dev}->${p.crew} (${p.why})`).join('; '));
  check(a.crew === b.crew && c.crew === d.crew && a.crew !== c.crew, 'once a crew answers, a full one stays full: the next two start a second crew');
  await sleep(2500);
  check(a.m.isHost && c.m.isHost, 'each crew elected its own host');
  // hosts say their crews answer; crew A is busier
  const beat = setInterval(() => { a.m.status({ ready: true, inFlight: 3 }); c.m.status({ ready: true, inFlight: 0 }); }, 300);
  await sleep(1500);
  const v1 = await join('visitor1', 'visitor', 0, 0);
  check(v1.crew === c.crew, `a visitor goes to the less busy ready crew (${v1.crew})`);
  let list = await crews();
  console.log('     ', JSON.stringify(list.map((x) => [x.crew, x.devices, x.visitors, x.mem_mb, x.host && x.host.ready])));
  check(list.length === 2 && list.every((x) => x.devices === 2 && x.mem_mb >= 1400), 'the directory sees both crews, 1400 MB or more each (one has a newcomer on its way)');
  clearInterval(beat);
  // contribution credit (11-27): the host counts each device's words; only the host is believed
  a.m.status({ ready: true, inFlight: 0, work: { devone1: { words: 10, layer_words: 120 }, devtwo2: { words: 10, layer_words: 80 } }, served: 10 });
  b.m.status({ ready: true, inFlight: 0, work: { devtwo2: { words: 9999, layer_words: 9999 } }, served: 9999 });   // not the host: ignored
  await sleep(1500);
  const st = async (dev) => (await fetch(`${BASE}/stats?${TOK}&dev=${dev}`)).json();
  const s1 = await st('devone1'), s2 = await st('devtwo2'), s3 = await st('devthree');
  console.log('     ', JSON.stringify([s1, s2, s3].map((x) => [x.dev, x.words, x.layer_words, x.network_words])));
  check(s1.words === 10 && s1.layer_words === 120 && s2.words === 10 && s2.layer_words === 80, 'the host credits each device for the words it helped write');
  check(s2.words < 9999 && s3.words === 0 && s1.network_words === 10, "a device that isn't the host can't credit itself");
  list = await crews();
  check(list.find((x) => x.crew === a.crew).words_served === 10, 'the network view sees words written per crew');
  // 11-27: the host's device tiles and what the crew is doing reach everyone
  a.m.status({ ready: false, inFlight: 0, phase: 'loading layers', gear: [{ dev: 'devone1', host: true, layers: [0, 12], state: 'serving', kind: 'desktop' }, { dev: 'devtwo2', layers: [12, 24], state: 'serving' }] });
  await sleep(1500);
  list = await crews();
  const ca = list.find((x) => x.crew === a.crew);
  check(ca.gear.length === 2 && ca.gear[0].name === 'devone1' && ca.host.phase === 'loading layers', 'every page sees the crew\'s devices and what it is doing');
  // a model the site doesn't serve falls back to the main model (never an empty directory);
  // two served models side by side: scripts/models_test.mjs
  const other = await (await fetch(`${BASE}/crews?${TOK}&model=other-model`)).json();
  check(Array.isArray(other.crews) && other.crews.length === 2, 'an unknown model falls back to the main model\'s crews');
  const net = await fetch(`${BASE}/network?${TOK}`);
  check(net.ok && (await net.text()).includes('The network'), 'the network page is served');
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
