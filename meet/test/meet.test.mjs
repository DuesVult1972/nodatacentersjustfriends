// Meeting point tests against Cloudflare's local runner (wrangler dev): gate, election,
// fencing, records, signaling, relay, switching with conditions, no flapping, handover
// timeout, owner preference, newer-code reload. Fast timings via --var.
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';

const PORT = 8787 + Math.floor(Math.random() * 500);
const BASE = `http://127.0.0.1:${PORT}`;
const WSB = `ws://127.0.0.1:${PORT}`;
const TOKEN = 'nodatacentersjustfriends';
const vars = { TTL_MS: 3000, GATHER_MS: 800, HOLD_MS: 3000, DRAIN_MS: 2500, QUIET_MS: 1500, BUSY_CAP_MS: 60000, TICK_MS: 250, MARGIN: 0.25, CODE_VERSION: 'v1' };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const dev = spawn('npx', ['wrangler', 'dev', '--local', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-test-${PORT}`,
  ...Object.entries(vars).flatMap(([k, v]) => ['--var', `${k}:${v}`])], { cwd: new URL('..', import.meta.url).pathname, stdio: ['ignore', 'pipe', 'pipe'] });
let log = '';
dev.stdout.on('data', (d) => { log += d; });
dev.stderr.on('data', (d) => { log += d; });

async function up() {
  for (let i = 0; i < 120; i++) {
    try { if ((await fetch(BASE + '/healthz')).ok) return; } catch (e) {}
    await sleep(500);
  }
  throw new Error('wrangler dev did not start:\n' + log.slice(-2000));
}

class Peer {
  constructor(id, { score = 0, owner = false, code = 'v1', renew = true } = {}) {
    this.id = id; this.msgs = []; this.bins = []; this.epoch = 0; this.host = null; this.autoRenew = renew;
    const q = new URLSearchParams({ token: TOKEN, dev: id, code, name: id });
    if (owner) q.set('owner', 'sim-owner-key');
    this.ws = new WebSocket(`${WSB}/meet?${q}`);
    this.ws.binaryType = 'arraybuffer';
    this.open = new Promise((ok, bad) => { this.ws.onopen = ok; this.ws.onerror = bad; });
    this.ws.onmessage = (e) => {
      if (typeof e.data !== 'string') { this.bins.push(new Uint8Array(e.data)); return; }
      const m = JSON.parse(e.data); this.msgs.push(m);
      if (m.op === 'host') { this.host = m.dev; this.epoch = m.epoch; }
      if (m.op === 'welcome' && m.host) { this.host = m.host.dev; this.epoch = m.host.epoch; }
      if (m.op === 'handover' && this.onHandover) this.onHandover(m);
    };
    this.timer = setInterval(() => {
      if (this.autoRenew && this.host === this.id && this.ws.readyState === 1) this.send({ op: 'renew', epoch: this.epoch });
    }, 800);
    this.score = score;
  }
  async ready() { await this.open; if (this.score) this.send({ op: 'candidate', score: this.score }); return this; }
  send(m) { this.ws.send(JSON.stringify(m)); }
  close() { clearInterval(this.timer); this.ws.close(); }
  async waitFor(pred, ms = 6000, what = 'message') {
    const end = Date.now() + ms;
    while (Date.now() < end) { const m = this.msgs.find(pred); if (m) return m; await sleep(50); }
    throw new Error(`${this.id}: timed out waiting for ${what}`);
  }
  async waitHost(dev, ms = 8000) {
    const end = Date.now() + ms;
    while (Date.now() < end) { if (this.host === dev) return; await sleep(50); }
    throw new Error(`${this.id}: host is ${this.host}, expected ${dev}`);
  }
}

const results = [];
async function test(name, fn) {
  try { await fn(); results.push(['PASS', name]); }
  catch (e) { results.push(['FAIL', name, e.message]); }
}

try {
  await up();

  await test('gate: invite page without a code, app with it, meet refuses', async () => {
    assert.match(await (await fetch(BASE + '/')).text(), /invite/i);
    const r = await fetch(BASE + '/?token=' + TOKEN);
    assert.match(await r.text(), /app/);
    assert.match(r.headers.get('set-cookie') || '', /ndc_token=/);
    const refused = await new Promise((ok) => { const w = new WebSocket(`${WSB}/meet?dev=dev-x1`);
      w.onopen = () => { w.close(); ok(false); }; w.onerror = () => ok(true); });
    assert.ok(refused, 'meet opened without an invite');
    assert.equal((await fetch(BASE + '/shard?x=1')).status, 401);
  });

  const a = await new Peer('dev-a', { score: 10 }).ready();
  const b = await new Peer('dev-b', { score: 30 }).ready();
  const c = await new Peer('dev-c').ready();

  await test('first election: the best candidate hosts, everyone agrees on the epoch', async () => {
    await a.waitHost('dev-b'); await b.waitHost('dev-b'); await c.waitHost('dev-b');
    assert.equal(a.epoch, b.epoch); assert.equal(b.epoch, c.epoch);
  });

  await test('host gets the device list', async () => {
    await b.waitFor((m) => m.op === 'peer' && m.dev === 'dev-c', 4000, 'peer dev-c');
  });

  await test('only the host renews; others are told they are not host', async () => {
    a.send({ op: 'renew', epoch: a.epoch });
    await a.waitFor((m) => m.op === 'not_host', 3000, 'not_host');
    await b.waitFor((m) => m.op === 'renewed', 3000, 'renewed');
  });

  await test('records: only the host (current epoch) writes; anyone reads', async () => {
    a.send({ op: 'records_put', epoch: a.epoch, data: { limits: { evil: 1 } } });
    b.send({ op: 'records_put', epoch: b.epoch, data: { limits: { 'dev-c': { best: 4 } } } });
    await sleep(400);
    c.send({ op: 'records_get' });
    const r = await c.waitFor((m) => m.op === 'records', 3000, 'records');
    assert.deepEqual(r.data, { limits: { 'dev-c': { best: 4 } } });
  });

  await test('signaling: a WebRTC offer reaches its device with the sender', async () => {
    a.send({ op: 'rtc', to: 'dev-c', kind: 'offer', sid: 's1', sdp: 'v=0 fake' });
    const m = await c.waitFor((x) => x.op === 'rtc' && x.sid === 's1', 3000, 'rtc');
    assert.equal(m.from, 'dev-a'); assert.equal(m.to, undefined);
  });

  await test('relay: binary frames reach the target, labelled with the sender', async () => {
    // 12-02: [to length][to][sid length][sid][bytes]; the receiver gets [from length][from][sid length][sid][bytes]
    const to = new TextEncoder().encode('dev-b'), sid = new TextEncoder().encode('r1');
    const f = new Uint8Array(2 + to.length + sid.length + 3); f[0] = to.length; f.set(to, 1); f[1 + to.length] = sid.length; f.set(sid, 2 + to.length); f.set([7, 8, 9], 2 + to.length + sid.length);
    a.ws.send(f);
    const end = Date.now() + 3000;
    while (!b.bins.length && Date.now() < end) await sleep(30);
    const g = b.bins[0]; assert.ok(g, 'no frame');
    const n = g[0], from = new TextDecoder().decode(g.subarray(1, 1 + n)), sn = g[1 + n];
    assert.equal(from, 'dev-a'); assert.equal(new TextDecoder().decode(g.subarray(2 + n, 2 + n + sn)), 'r1');
    assert.deepEqual([...g.subarray(2 + n + sn)], [7, 8, 9]);
  });

  let oldEpoch;
  await test('host leaves: the next best takes over at once with a new epoch', async () => {
    oldEpoch = b.epoch;
    b.close();
    await a.waitHost('dev-a', 5000); await c.waitHost('dev-a', 5000);
    assert.ok(a.epoch > oldEpoch);
  });

  await test('fencing: the old host comes back and is refused with its old epoch', async () => {
    const b2 = await new Peer('dev-b', { score: 0, renew: false }).ready();
    b2.send({ op: 'renew', epoch: oldEpoch });
    await b2.waitFor((m) => m.op === 'not_host', 3000, 'not_host');
    b2.send({ op: 'records_put', epoch: oldEpoch, data: { stale: true } });
    await sleep(300);
    c.msgs.length = 0; c.send({ op: 'records_get' });
    const r = await c.waitFor((m) => m.op === 'records', 3000, 'records');
    assert.equal(r.data.stale, undefined);
    b2.close();
  });

  await test('no flapping: a slightly better device never takes the lease', async () => {
    const e = await new Peer('dev-e', { score: 11 }).ready();     // 10% better < 25% margin
    await sleep(vars.HOLD_MS + vars.DRAIN_MS + 1500);
    assert.equal(c.host, 'dev-a'); assert.ok(!a.msgs.some((m) => m.op === 'handover'));
    e.close();
  });

  // 12-01 (Butch: "my macbook shouldnt have any special code"): no owner bonus; a clearly
  // better device (more than 25% above the host, held for the hold time) takes over cleanly
  await test('a clearly better device takes over: the host hands over cleanly after the hold', async () => {
    a.onHandover = (m) => a.send({ op: 'release', epoch: a.epoch });   // drains, then releases
    const better = await new Peer('dev-better', { score: 16 }).ready();   // 16 > 10 x 1.25
    const h = await a.waitFor((m) => m.op === 'handover', vars.HOLD_MS + 4000, 'handover');
    assert.equal(h.to, 'dev-better');
    await c.waitHost('dev-better', 5000);
    assert.equal((c.msgs.filter((m) => m.op === 'host').at(-1) || {}).why, 'handed over');
    a.onHandover = null;
    globalThis.better = better;
  });

  await test('handover timeout: a host that ignores the handover loses the lease anyway', async () => {
    const better = globalThis.better;
    const big = await new Peer('dev-big', { score: 100 }).ready();      // 100 > 16 x 1.25
    await better.waitFor((m) => m.op === 'handover', vars.HOLD_MS + 4000, 'handover');   // it ignores it
    await c.waitHost('dev-big', vars.DRAIN_MS + 4000);
    assert.match((c.msgs.filter((m) => m.op === 'host').at(-1) || {}).why, /timed out/);
    big.close(); better.close();
  });

  // 12-01 (iPad Deep Brief): the host stepped down in the gap between two waves and the whole
  // crew reloaded mid-answer. A busy host is not moved until it has been idle QUIET_MS.
  await test('a busy host is not moved mid-answer, only once it has been idle', async () => {
    const busy = await new Peer('dev-busy', { score: 5000 }).ready();
    busy.onHandover = () => busy.send({ op: 'release', epoch: busy.epoch });
    await c.waitHost('dev-busy', vars.HOLD_MS + vars.DRAIN_MS + 6000);
    busy.onHandover = null;
    let inFlight = 1;
    const beat = setInterval(() => busy.send({ op: 'status', ready: true, inFlight }), 200);
    const huge = await new Peer('dev-huge', { score: 50000 }).ready();
    await sleep(vars.HOLD_MS + vars.DRAIN_MS + 2000);
    assert.equal(c.host, 'dev-busy'); assert.ok(!busy.msgs.some((m) => m.op === 'handover'), 'no handover while busy');
    inFlight = 0;                                              // the answer is done
    await busy.waitFor((m) => m.op === 'handover', vars.QUIET_MS + 3000, 'handover once idle');
    await c.waitHost('dev-huge', vars.DRAIN_MS + 4000);
    clearInterval(beat); busy.close(); huge.close();
  });

  await test('newer code: a page on old code is told to reload', async () => {
    const old = await new Peer('dev-old', { code: 'v0' }).ready();
    await old.waitFor((m) => m.op === 'reload', 3000, 'reload');
    old.close();
  });

  // 12-01 (live): a host that stops renewing but stays connected (a closed lid, a background
  // tab) used to win its lease straight back every time; after two lapses another device hosts
  await test('a host that keeps missing its renewals gives way to another device', async () => {
    const quiet = await new Peer('dev-quiet', { score: 500 }).ready();
    await c.waitHost('dev-quiet', vars.HOLD_MS + vars.DRAIN_MS + 6000);
    quiet.autoRenew = false;                                   // goes quiet, socket stays open
    const backup = await new Peer('dev-backup', { score: 20 }).ready();
    await c.waitFor((m) => m.op === 'host' && m.dev === 'dev-quiet' && /lease expired/.test(m.why || ''), vars.TTL_MS * 3, 'won back once');
    const moved = await c.waitFor((m) => m.op === 'host' && m.dev === 'dev-backup', vars.TTL_MS * 4, 'moved');
    assert.match(moved.why || '', /missing its renewals/);
    quiet.close(); backup.close();
  });

  await test('no capable device: the host leaves, nobody can host, everyone hears "no host"', async () => {
    a.send({ op: 'candidate', score: 0 });
    await sleep(300);
    // dev-big and dev-better closed; a withdrew; host was dev-big -> gone
    await c.waitFor((m) => m.op === 'host' && m.dev === null, 6000, 'host null');
  });

  a.close(); c.close();
} catch (e) {
  results.push(['FAIL', 'setup', e.message]);
} finally {
  dev.kill('SIGTERM');
}
for (const r of results) console.log(r.join(' | '));
const failed = results.filter((r) => r[0] !== 'PASS').length;
console.log(failed ? `${failed} FAILED` : `ALL ${results.length} PASS`);
process.exit(failed ? 1 : 0);
