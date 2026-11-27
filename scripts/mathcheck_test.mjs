// Math checks in the page host (11-27, docs/PARITY.md): honest devices pass; a device that
// returns wrong numbers is caught by another device's recomputation, banned (the meeting point
// is told), refused when it comes back, and the crew keeps answering exactly without it.
//   node scripts/mathcheck_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
// pages (the real page code) link to a page host; it measures them, plans with the page
// planner, loads them, and answers like the Python host. Then one device drops: the pool
// re-plans on the two left (+ the host's own layers) and still answers the same; an answer
// that loses a device mid-way starts over on the new chain.
//   node scripts/pagefleet_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
import { readFileSync, writeFileSync, unlinkSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
const [ORIGIN, REF] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(REF, 'utf8')).answers;
const ROOT = new URL('..', import.meta.url).pathname;
// real WebRTC between the simulated devices (chain mode links device to device)
const { createRequire } = await import('node:module');
const { RTCPeerConnection } = await import(createRequire(ROOT + 'scripts/package.json').resolve('node-datachannel/polyfill'));
globalThis.RTCPeerConnection = RTCPeerConnection;
globalThis.window = globalThis;
globalThis.location = new URL(ORIGIN + '/worker');
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), ORIGIN), o);
const store = {};
globalThis.localStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0 }, configurable: true }); } catch (e) {}
const dir = mkdtempSync(tmpdir() + '/pf-');
writeFileSync(`${dir}/shader.mjs`, await (await realFetch(ORIGIN + '/shader.js')).text());
const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
const { loadEdges, linkPair, CHAIN_FRAME_BYTES } = await import(ROOT + 'mesh/static/pagehost.mjs');
CHAIN_FRAME_BYTES.max = 8 * 1024 * 2;     // 8 rows a message: every prompt goes down the chain in pieces
const { PageFleet } = await import(ROOT + 'mesh/static/pagefleet.mjs');
const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());
const model = await (await realFetch(ORIGIN + '/host/model')).json();
const edges = await loadEdges('', fetch);
const events = [];
const mb = Math.floor(12 * model.layer_bytes / 1e6) + 1;     // each device holds 12 layers
const budgets = Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb]));
const bans = [];
const fleet = new PageFleet({ model, edges, budgets, hostMax: 4, workers: 3, settleMs: 800, spikeMaxMb: 400,
  upgrade: { gain: 0.15, holdMs: 1e9, everyMs: 1e9 }, check: { firstMs: 1e9, everyMs: 1e9, recheckMs: 1e9 },
  onBan: (dev, ms) => bans.push(dev),
  makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }),
  log: (e) => { events.push(e); if (['plan', 'chat_ready', 'worker_lost', 'math_check', 'math_check_near', 'device_failed_math', 'device_refused', 'math_check_skipped'].includes(e.event)) console.log('  ' + JSON.stringify(e).slice(0, 220)); } });
const { decodeFrame, encodeFrame } = await import(ROOT + 'mesh/static/pagehost.mjs');
const links = {}, liar = { on: false, name: '', chainOnly: false };
for (const name of ['dev-a', 'dev-b', 'dev-c', 'dev-d']) {
  const [hostEnd, devEnd] = linkPair(5);
  {                                 // the liar (a device carrying layers, picked below): its replies come back scrambled
    const send = devEnd.send;
    devEnd.send = (d) => {
      if (liar.on && liar.name === name && d instanceof ArrayBuffer) {
        const { header, blob } = decodeFrame(d);
        // a chain-only liar scrambles only the chain's final reply (no q_ms: not a direct request)
        if (header.op === 'forward' && header.ok && blob.length && (!liar.chainOnly || header.q_ms === undefined)) {
          const u = new Uint16Array(blob.slice().buffer);
          for (let i = 0; i < u.length; i += 3) u[i] ^= 0x8000;          // flip the sign of every third number
          return send(encodeFrame(header, new Uint8Array(u.buffer)));
        }
      }
      return send(d);
    };
  }
  page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd, onStatus: () => {} });
  links[name] = hostEnd;
  await fleet.add(hostEnd, name);
}
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
async function ask() {
  let bad = 0;
  for (const [prompt, want] of Object.entries(ref)) {
    const ids = tok.encode(tokMod.chatPrompt([{ role: 'user', content: prompt }]));
    const { ids: out } = await fleet.generate(ids, 24);
    const dec = tok.decoder(); const text = out.map((i) => dec(i)).join('').trim();
    if (text !== want) { bad++; console.log(`  DIFF ${JSON.stringify(text)}`); }
  }
  return bad;
}
await fleet.ready();
check((await ask()) === 0, 'crew answers exactly');
let r = await fleet.runChecks();
console.log('     ', JSON.stringify(r));
check(r.length >= 2 && r.every((x) => x.ok), 'honest devices pass the math check (recomputed by another device)');
liar.name = [...fleet.devices.values()].filter((d) => d.loaded && fleet.stages.includes(d.stage)).sort((a, b) => a.loaded[0] - b.loaded[0])[0].name;
console.log('      the liar:', liar.name);
liar.on = true;
r = await fleet.runChecks();
console.log('     ', JSON.stringify(r));
check(r.some((x) => x.name === liar.name && !x.ok), 'the lying device is caught');
check(bans.includes(liar.name) && fleet.isBanned(liar.name), 'it is banned, and the meeting point is told (every later host refuses it)');
check(!r.some((x) => x.name !== liar.name && !x.ok), 'honest devices are not blamed');
await new Promise((ok) => setTimeout(ok, 3000));
await fleet.ready();
check(!fleet.devices.has(liar.name), 'it is out of the crew');
check((await ask()) === 0, 'the crew re-plans without it and still answers exactly');
const [h2, d2] = linkPair(5);
page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => d2, onStatus: () => {} });
await fleet.add(h2, liar.name);
check(events.some((e) => e.event === 'device_refused' && e.name === liar.name), 'when it comes back it is refused');
// a sneakier liar: honest on direct checks, cheats only on real chain traffic (the last device)
liar.on = false;
await fleet.ready();
liar.name = [...fleet.devices.values()].filter((d) => d.loaded && fleet.stages.includes(d.stage)).sort((a, b) => b.loaded[0] - a.loaded[0])[0].name;
liar.chainOnly = true; liar.on = true;
console.log('      the chain-only liar:', liar.name);
const before = bans.length;
r = await fleet.runChecks();
console.log('     ', JSON.stringify(r));
check(r.filter((x) => x.name !== 'chain').every((x) => x.ok), 'it passes every direct check (honest there)');
check(r.some((x) => x.name === 'chain' && !x.ok), 'but the check shaped like real chain traffic catches the chain');
for (let i = 0; i < 720 && bans.length === before; i++) await new Promise((ok) => setTimeout(ok, 250));
check(bans.includes(liar.name), `the hunt finds it (${bans.slice(before).join(', ') || 'nobody'}) and bans it`);
await fleet.ready();
liar.on = false;
check((await ask()) === 0, 'the crew still answers exactly');
console.log(fails ? `${fails} FAILED` : 'MATH CHECKS: ALL PASS');
fleet.close();
process.exit(fails ? 1 : 0);
