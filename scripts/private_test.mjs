// Friends-only crews and trusted hosts (11-27, docs/PRIVACY.md).
//   node scripts/private_test.mjs
import { spawn } from 'node:child_process';
const ROOT = new URL('..', import.meta.url).pathname;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const { MeetClient } = await import(ROOT + 'mesh/static/meetclient.mjs');
const { privateCrewOf, newCrewCode } = await import(ROOT + 'mesh/static/contribute.mjs');
const PORT = 9900 + Math.floor(Math.random() * 90);
const meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-pv-${PORT}`,
  '--var', 'GATHER_MS:300', '--var', 'TICK_MS:250', '--var', 'REPORT_MS:500', '--var', 'NEED_MB:1000', '--var', 'FILES_ORIGIN:',
  '--var', 'HOST_TRUST:owner', '--var', 'OWNER_KEY:test-owner-key', '--var', 'DIAG_KEY:test-diag-key'], { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true });
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
const kill = () => { try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {} };
setTimeout(() => { console.log('FAIL: over 2 minutes'); kill(); process.exit(1); }, 120000).unref();
for (let i = 0; ; i++) {
  try { if ((await fetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {}
  if (i > 160) { console.log(mlog.slice(-1500)); kill(); throw new Error('meeting point did not start'); }
  await sleep(250);
}
const BASE = `http://127.0.0.1:${PORT}`, TOK = 'token=nodatacentersjustfriends';
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const open = [];
const client = async (dev, crew, score, owner = '') => {
  const m = new MeetClient({ url: `ws://127.0.0.1:${PORT}/meet?${TOK}${owner ? '&owner=' + owner : ''}`, dev, code: '', name: dev, score, crew, role: 'device', mem: 700 });
  m.onReload = () => {}; await m.ready; open.push(m); return m;
};
try {
  const code = newCrewCode();
  const p1 = await privateCrewOf(code), p2 = await privateCrewOf(' ' + code.toUpperCase() + ' ');
  check(/^p_[0-9a-f]{16}$/.test(p1) && p1 === p2, `a crew code gives the same hidden crew name on every device (${p1})`);
  check((await privateCrewOf('other-code-1234')) !== p1 && !(await privateCrewOf('short')), 'another code gives another crew; short codes are refused');
  // trusted hosts: a stranger's strong device can't host a public crew; the owner's can
  const stranger = await client('stranger1', 'net', 50);
  await sleep(1500);
  check(!stranger.host, 'HOST_TRUST=owner: a stranger never hosts a public crew');
  const ownerDev = await client('ownermac', 'net', 5, 'test-owner-key');
  for (let i = 0; i < 20 && ownerDev.host !== 'ownermac'; i++) await sleep(250);
  check(ownerDev.host === 'ownermac' && stranger.host === 'ownermac', "the owner's machine hosts it");
  // friends-only crew: members host it themselves; the directory never learns it exists
  const f1 = await client('friend01', p1, 20), f2 = await client('friend02', p1, 10);
  for (let i = 0; i < 20 && !f1.isHost; i++) await sleep(250);
  check(f1.isHost && f2.host === 'friend01', 'in a friends-only crew a member hosts (all members are trusted)');
  await sleep(1500);
  const crews = (await (await fetch(`${BASE}/crews?${TOK}`)).json()).crews.map((c) => c.crew);
  check(crews.includes('net') && !crews.some((c) => c.startsWith('p_')), `the directory never lists it (${crews.join(', ')})`);
  const placed = await (await fetch(`${BASE}/crew?${TOK}&dev=newphone1&role=visitor`)).json();
  check(!placed.crew.startsWith('p_'), `a stranger's questions never go to it (sent to ${placed.crew})`);
  // 12-01 (alpha prep): pages send their reports; only the owner reads them
  const sent = await fetch(`${BASE}/diag?${TOK}`, { method: 'POST', body: JSON.stringify({ dev: 'diagdev1', name: 'test', events: [{ event: 'x' }] }) });
  const big = await fetch(`${BASE}/diag?${TOK}`, { method: 'POST', body: JSON.stringify({ dev: 'diagdev2', events: ['y'.repeat(70000)] }) });
  const anyone = await fetch(`${BASE}/diag?${TOK}`), wrong = await fetch(`${BASE}/diag?${TOK}`, { headers: { 'X-Diag-Key': 'guess' } });
  const ownerRead = await fetch(`${BASE}/diag?${TOK}`, { headers: { 'X-Diag-Key': 'test-diag-key' } });
  const pages = ownerRead.ok ? (await ownerRead.json()).pages : {};
  check(sent.ok && big.status === 413 && anyone.status === 403 && wrong.status === 403 && !!pages.diagdev1 && !pages.diagdev2,
    `diagnostics: a page's report is taken (${sent.status}), a huge one refused (${big.status}); reading needs the owner's key (none ${anyone.status}, wrong ${wrong.status}, owner ${ownerRead.status})`);
} catch (e) { console.log('FAIL ' + (e.stack || e.message)); fails++; }
for (const m of open) { try { m.close(); } catch (e) {} }
kill();
console.log(fails ? `${fails} FAILED` : 'FRIENDS-ONLY + TRUSTED HOSTS: ALL PASS');
process.exit(fails ? 1 : 0);
