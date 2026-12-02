// Words stay on the asker's device (11-27, docs/PRIVACY.md; Butch: "build then test to see if
// its a big speed hit"). One visitor asks the old way (text to the host), one keeps its words:
// it turns them into numbers and back itself, and the crew runs only the middle of the model.
// Same exact answers; the host never gets the text; and the speed cost with home-internet
// delays on every link (DELAY_MS each way, default 25 = 50 ms round trips).
//   node scripts/words_local_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
// (setup below is shared with contribute_test.mjs)
// Contribute end to end (Decision #184; Butch 11-26: "plug and play for anyone by just going
// to site and hitting contribute"). Every simulated browser runs only the Contribute code;
// nothing is told who hosts. Real meeting point (Cloudflare's local runner), real WebRTC
// (node-datachannel), real device page code, the 0.6B test model.
//   1. laptop + 2 phones join: the laptop wins the lease, hosts, answers like the Python host
//   2. a stronger desktop joins: after the hold the laptop drains and hands over; everyone
//      relinks to the desktop; same answers
//   3. the desktop vanishes: the lease falls back to the laptop; same answers
//
//   node scripts/contribute_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, unlinkSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { createRequire } from 'node:module';

const [ORIGIN, REF] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(REF, 'utf8')).answers;
const ROOT = new URL('..', import.meta.url).pathname;
const require = createRequire(ROOT + 'scripts/package.json');
const { RTCPeerConnection } = await import(require.resolve('node-datachannel/polyfill'));
globalThis.RTCPeerConnection = RTCPeerConnection;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
globalThis.window = globalThis;
globalThis.location = new URL(ORIGIN + '/worker');
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), ORIGIN), o);
const store = {};
// the simulated browsers share one process: a real browser's own crash markers (a memory
// test cut off mid-way) must not leak between them, or one page's test in progress looks
// like a crash to the next page measured at the same time
const PER_BROWSER = new Set(['qm_spike', 'qm_spike_cap']);
globalThis.localStorage = { getItem: (k) => (PER_BROWSER.has(k) ? null : k in store ? store[k] : null),
  setItem: (k, v) => { if (!PER_BROWSER.has(k)) store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0 }, configurable: true }); } catch (e) {}

const PORT = 8900 + Math.floor(Math.random() * 300);
let meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-ct-${PORT}`,
  '--var', 'GATHER_MS:500', '--var', 'TICK_MS:250', '--var', 'TTL_MS:15000', '--var', 'HOLD_MS:3000', '--var', 'DRAIN_MS:15000', '--var', 'QUIET_MS:2000', '--var', 'MARGIN:0.25'],
  { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'], detached: true });
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
for (let i = 0; ; i++) {
  try { if ((await realFetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {}
  if (i > 120) { console.log(mlog.slice(-1500)); throw new Error('meeting point did not start'); }
  await sleep(500);
}
const MEET = `ws://127.0.0.1:${PORT}/meet?token=nodatacentersjustfriends`;
const CREW = `http://127.0.0.1:${PORT}/crew?token=nodatacentersjustfriends`;   // 11-27: through the directory


globalThis.NDC_DEBUG = !!process.env.NDC_DEBUG;
const DELAY = +(process.env.DELAY_MS ?? 25);
// DIRECT=1: the host carries no layers (as on the site), so the asker talks to the chain itself
const DIRECT = !!process.env.DIRECT;
// PHONE=1: the private asker is a phone: a 4-bit copy of the output layer + exact common rows
const PHONE = !!process.env.PHONE;
const killMeet = () => { try { process.kill(-meet.pid, 'SIGKILL'); } catch (e) {} };
setTimeout(() => { console.log('FAIL: over 8 minutes'); killMeet(); process.exit(1); }, 480000).unref();
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const people = {};
// every link's sends arrive DELAY ms later (one way), like two homes on the internet
const slow = (link) => { if (!DELAY || link.__slow) return link; const s = link.send.bind(link); link.send = (d) => setTimeout(() => { try { s(d); } catch (e) {} }, DELAY); link.__slow = true; return link; };
try {
  const dir = mkdtempSync(tmpdir() + '/wl-');
  writeFileSync(`${dir}/shader.mjs`, await (await realFetch(ORIGIN + '/shader.js')).text());
  const page = await import(`${dir}/shader.mjs`); unlinkSync(`${dir}/shader.mjs`);
  const { loadEdges } = await import(ROOT + 'mesh/static/pagehost.mjs');
  const { Contributor } = await import(ROOT + 'mesh/static/contribute.mjs');
  const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
  const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());
  const model = await (await realFetch(ORIGIN + '/host/model')).json();
  const mb = Math.floor((DIRECT ? 14 : 12) * model.layer_bytes / 1e6) + 1;
  const budgets = Object.fromEntries(['desktop', 'desktop-cpu', 'desktop-webgl', 'ios', 'ios-cpu', 'ios-webgl'].map((k) => [k, mb]));
  const edges = await loadEdges('', fetch);
  const hostKit = async () => ({ model, edges, tok, chatPrompt: tokMod.chatPrompt,
    makeLocal: (a, b) => page.createCpuEngine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }) });
  let phoneStats = null, mism = 0, steps = 0, rowFetches = 0, rowsFetched = 0, buildMs = 0, nextMs = 0;
  const askKit = async () => {
    const full = await loadEdges('', fetch);
    if (!PHONE) return { tok, chatPrompt: tokMod.chatPrompt, edges: full };   // the asker's own copy
    const { buildPhoneHead, makePhoneEdges, PHONE: PH } = await import(ROOT + 'mesh/static/pagehost.mjs');
    if (process.env.GAPX) PH.gapX = +process.env.GAPX;
    const meta = await (await realFetch(ORIGIN + '/host/edges/meta', { headers: { 'X-NDC-Token': 'nodatacentersjustfriends' } })).json();
    const buf = await (await realFetch(ORIGIN + '/host/edges', { headers: { 'X-NDC-Token': 'nodatacentersjustfriends' } })).arrayBuffer();
    const headU16 = new Uint16Array(buf, meta.embed[0], meta.embed[1] / 2);        // tied: the head is the embedding
    const t0 = Date.now();
    const head = buildPhoneHead(headU16, meta.vocab, meta.hidden);
    buildMs = Date.now() - t0;
    const pe = makePhoneEdges({ head, norm: new Float32Array(buf.slice(meta.norm[0], meta.norm[0] + meta.norm[1])), eps: meta.eps, eos: meta.eos, model: meta.model,
      readRows: async (ids) => { rowFetches++; rowsFetched += ids.length; return new Map(ids.map((id) => [id, headU16.slice(id * meta.hidden, (id + 1) * meta.hidden)])); } });
    phoneStats = pe.stats;
    const nx = pe.next.bind(pe);
    pe.next = async (h) => { const t = Date.now(); const a = await nx(h); nextMs += Date.now() - t; steps++; if (a !== full.next(h)) mism++; return a; };
    console.log(`      phone copy: ${((head.q.length + head.scale.length * 4 + head.keep.length * 2) / 1e6).toFixed(0)} MB (built in ${(buildMs / 1000).toFixed(1)} s) instead of ${(meta.embed[1] / 1e6).toFixed(0)} MB`);
    return { tok, chatPrompt: tokMod.chatPrompt, edges: pe };
  };
  const events = [];
  const FACTS = { laptop: { webgpu: true, memoryMb: 8192, msPerLayer: 20, plugged: true }, phone: { webgpu: false, mobile: true } };
  const join = (name, kind, contribute = true, extra = {}) => {
    const c = new Contributor({ meetUrl: MEET, crewUrl: CREW, dev: name, name, page, hostKit, contribute, measure: async () => FACTS[kind],
      rescoreMs: 1000, relinkMs: 500, ...extra,
      fleetOpts: { budgets, hostMax: DIRECT ? 0 : 4, workers: DIRECT ? 2 : 3, settleMs: 800, spikeMaxMb: 400, upgrade: { gain: 0.15, holdMs: 1e9, everyMs: 1e9 } },
      log: (e) => { e.who = name; e.t = Date.now(); events.push(e); } });
    // delays on every link this page opens (to the host) and accepts (as host)
    const wrap = () => {
      if (!c.meet || c.meet.__wrapped) return; c.meet.__wrapped = true;
      const lt = c.meet.linkToHost.bind(c.meet);
      c.meet.linkToHost = async (...a) => slow(await lt(...a));
      const oc = c.meet.onChat, ol = c.meet.onLink;
      c.meet.onChat = (link, from) => oc(slow(link), from);
      c.meet.onLink = (link, from) => ol(slow(link), from);
    };
    const j = c._join.bind(c);
    c._join = async (crew) => { const r = j(crew); wrap(); return r; };
    people[name] = c; return c.start();
  };
  const measured = (n) => events.filter((e) => e.event === 'device_measured').length >= n;
  await join('laptop', 'laptop'); await sleep(1500);
  await join('phone-a', 'phone'); for (let i = 0; i < 400 && !measured(1); i++) await sleep(250);
  if (!DIRECT) { await join('phone-b', 'phone'); for (let i = 0; i < 400 && !measured(2); i++) await sleep(250); }
  else if (!process.env.HOSTDEV) { await join('phone-b', 'phone'); for (let i = 0; i < 400 && !measured(2); i++) await sleep(250); }
  // HOSTDEV=1 (12-02 live: the host's own device slot carried layers, last in the chain, and every
  // link to it failed): one phone, the host's own slot carries the rest
  for (let i = 0; i < 720 && !(people.laptop.fleet && people.laptop.fleet.status === 'ready'); i++) await sleep(250);
  const chain = events.filter((e) => e.event === 'chat_ready').pop();
  if (process.env.HOSTDEV) {
    // live order: the host's own slot LAST, so the phone has to open the link in to it
    const fl = people.laptop.fleet, cur = fl.current, ev0 = events.length;
    const names = [...cur.names].reverse();
    await (fl.planning = fl.planning.then(() => fl._apply(cur.plan, names, cur.ranges)));
    for (const e of events.slice(ev0)) if (/chain_|health|chat_ready|plan$|host_device/.test(e.event)) console.log('      ev', JSON.stringify(e).slice(0, 240));
    // 12-02: hops next to the host's own slot and its reply to the asker go by the host (live, a
    // direct link into the slot never opened); answers stay word for word and stay off the host's steps
    let toSlot = 0, toAsker = 0;
    const ts = fl._toSlot.bind(fl), ta = fl._toAsker.bind(fl);
    fl._toSlot = (...a) => { toSlot++; return ts(...a); }; fl._toAsker = (...a) => { toAsker++; return ta(...a); };
    globalThis.__hostdevCheck = () => ({ toSlot, toAsker });
  }
  console.log('      chain:', JSON.stringify(chain && chain.stages), 'host layers', JSON.stringify(chain && chain.host));
  await join('plain', 'laptop', false);
  await join('private', 'laptop', false, { askKit });
  for (let i = 0; i < 80 && !(people.plain.meet.host && people.private.meet.host); i++) await sleep(250);
  const ask = async (who, prompt) => { const t = Date.now(); let n = 0;
    const text = (await people[who].chat([{ role: 'user', content: prompt }], { maxTokens: 24, onText: () => { n++; } })).trim();
    return { text, n, s: (Date.now() - t) / 1000 }; };
  let hostSteps = 0;                       // private numbers that went through the host
  const fh = people.laptop.fleet.forwardHidden.bind(people.laptop.fleet);
  people.laptop.fleet.forwardHidden = (...a) => { hostSteps++; return fh(...a); };
  // warm both paths (links open, the asker's own layers loaded)
  await ask('plain', 'hi'); await ask('private', 'hi');
  const asksBefore = events.filter((e) => e.event === 'chat_ask' && e.who === 'laptop').length;
  let same = 0, words = { plain: 0, private: 0 }, secs = { plain: 0, private: 0 };
  for (const [prompt, want] of Object.entries(ref)) {
    for (const who of ['plain', 'private']) {
      const r = await ask(who, prompt);
      if (r.text === want) same++; else console.log(`  DIFF (${who}) ${JSON.stringify(r.text)} vs ${JSON.stringify(want)}`);
      words[who] += r.n; secs[who] += r.s;
    }
  }
  check(same === 6, 'both ways give the exact reference answers (3 questions each)');
  if (process.env.HOSTDEV) {
    const c = globalThis.__hostdevCheck(), t = events.filter((e) => e.event === 'private_timing' && e.who === 'private').pop() || {};
    check(c.toSlot > 0 && c.toAsker > 0 && t.direct === true && !events.some((e) => e.event === 'chain_off'),
      `the host's own slot last in the chain: its hops and its reply go by the host, answers exact and direct (${JSON.stringify(c)}, direct ${t.direct})`);
  }
  // 11-29 (live: a Deep Brief's brief was cut mid-word): a private answer that lasts longer than
  // the host's idle limit still finishes (the asker tells the host it's alive)
  if (DIRECT && !process.env.ONLY_PIECES) {   // the direct path is where the host can't see the steps
    for (const p of Object.values(people)) p.pvIdleMs = 6000;
    const [p0, want0] = Object.entries(ref)[0];
    const t0 = Date.now(); const r0 = await ask('private', p0);
    check(r0.text === want0 && Date.now() - t0 > 6000, `a private answer longer than the host's idle limit finishes whole (${((Date.now() - t0) / 1000).toFixed(1)} s vs a 6 s limit)`);
    for (const p of Object.values(people)) p.pvIdleMs = 0;
    // 12-01 (live: after the host changed, the iPad's retry failed with "The object is in an
    // invalid state" and every later part went through the host): the link to the first device
    // dies mid-answer; the answer still finishes word for word and the next one is direct again
    const [p2, want2] = Object.entries(ref)[2];
    const before = hostSteps;
    const cut = (async () => { for (let i = 0; i < 200 && !people.private._pvFirst; i++) await sleep(25); await sleep(300);
      const f = people.private._pvFirst; if (f) (await f.p).close(); })();
    const r2 = await ask('private', p2); await cut;
    const retried = events.some((e) => e.event === 'chat_retry' && e.who === 'private');
    const r3 = await ask('private', p2);
    const lastT = events.filter((e) => e.event === 'private_timing' && e.who === 'private').pop() || {};
    check(r2.text === want2 && r3.text === want2 && retried && lastT.direct === true,
      `the link to the first device dies mid-answer: it still finishes whole, and the next answer is direct again (retried ${retried}, direct ${lastT.direct}${lastT.why_not_direct ? ', why not: ' + lastT.why_not_direct : ''})`);
    hostSteps = before;                     // the retry may have gone through the host once
    // 12-01 (live: links that failed once while the crew formed stayed off for the whole run):
    // device-to-device links turned off come back by themselves and the next answer is direct
    const fl = people.laptop.fleet; fl.chainRetryMs = 3000;
    const ev0 = events.length;
    fl._chainOff('test: two devices could not link');
    for (let i = 0; i < 120 && !events.slice(ev0).some((e) => e.event === 'health_ok' && e.chain); i++) await sleep(250);
    const r4 = await ask('private', p2);
    const t4 = events.filter((e) => e.event === 'private_timing' && e.who === 'private').pop() || {};
    check(events.slice(ev0).some((e) => e.event === 'chain_retry') && r4.text === want2 && t4.direct === true,
      `device-to-device links that were turned off come back by themselves (retried ${events.slice(ev0).some((e) => e.event === 'chain_retry')}, next answer direct ${t4.direct})`);
    // 12-02 (live: a Deep Brief keeps answers running the whole time, so links switched off as it
    // started stayed off to the end): links come back while an answer runs; that answer finishes
    // word for word the host's way, and the next one is direct
    {
      fl.chainRetryMs = 600000; fl.chainOffMs = 0; fl.chainOkAt = 0;    // off for 10 minutes: only the live retry turns it back on
      fl._chainOff('test: two devices could not link');
      const ev1 = events.length;
      fl.coordinator = null; fl._schedule();
      // the crew re-formed the host's way: a check without the chain, then ready
      const starReady = () => { const l = events.slice(ev1); const h = l.findIndex((e) => e.event === 'health_ok' && e.chain === false); return h >= 0 && l.slice(h).some((e) => e.event === 'chat_ready'); };
      for (let i = 0; i < 240 && !starReady(); i++) await sleep(250);
      const [pa, wantA] = Object.entries(ref)[0];
      const A = ask('private', pa);
      for (let i = 0; i < 200 && fl.inFlight === 0; i++) await sleep(25);
      const ev2 = events.length;
      fl.chainOffMs = 0; fl.chainRetryMs = 500;
      fl._chainOff('test: two devices could not link');
      let liveOn = false;
      let runningWhenOn = false;
      for (let i = 0; i < 200 && !(liveOn = events.slice(ev2).some((e) => e.event === 'chain_on' && e.live)); i++) { runningWhenOn = fl.inFlight > 0; await sleep(100); }
      if (process.env.DEBUG_RELINK) for (const e of events.slice(ev1)) if (/chain|chat_ready|health|plan/.test(e.event)) console.log('      ev', e.who, JSON.stringify(e).slice(0, 200));
      if (process.env.DEBUG_RELINK) console.log('      inFlight', fl.inFlight, 'co chain', !!(fl.coordinator && fl.coordinator.stages.some((st) => st.constructor.name === 'ChainStage')), 'fl.chain', fl.chain);
      const B = await ask('private', p2);
      const tB = events.filter((e) => e.event === 'private_timing' && e.who === 'private').pop() || {};
      const rA = await A;
      check(liveOn && runningWhenOn && rA.text === wantA && B.text === want2 && tB.direct === true,
        `links come back while an answer runs: it finishes whole, the next answer is direct (back on mid-answer ${liveOn && runningWhenOn}, first right ${rA.text === wantA}, next direct ${tB.direct})`);
      fl.chainRetryMs = 3000;
    }
    hostSteps = before;
  }
  // 12-01 (phones keep their words by default now): a phone whose kit can't load still gets its
  // answer, sent as text, and the reason is kept (the app shows it on the question)
  if (!process.env.SKIP_NOKIT) {
    await join('nokit', 'laptop', false, { askKit: async () => { throw Object.assign(new Error('test: no room for the kit'), { noKit: true }); } });
    for (let i = 0; i < 80 && !people.nokit.meet.host; i++) await sleep(250);
    const [p1, want1] = Object.entries(ref)[1];
    const r1 = await ask('nokit', p1);
    check(r1.text === want1 && people.nokit.wordsAsText === 'test: no room for the kit' && events.some((e) => e.event === 'words_as_text' && e.who === 'nokit'),
      `a phone that can't keep its words still gets the right answer, as text, and says why (${JSON.stringify(people.nokit.wordsAsText)})`);
  }
  if (process.env.ONLY_PIECES) process.env.SKIP_REST = '1';
  // 12-02 (live: a wave-2 part spent ~33 s reading its prompt, piece after piece): a prompt in many
  // pieces goes out all at once; same words, and faster than one piece at a time
  if (DIRECT) {
    const P = people.private, [pp, wantP] = Object.entries(ref)[1];
    P.pieceBytes = 3 * model.hidden * 2;                       // 3 rows a piece: many pieces
    const run = async (pipe) => { P.pipelinePieces = pipe; const r = await ask('private', pp); const t = events.filter((e) => e.event === 'private_timing' && e.who === 'private').pop() || {}; return { r, t }; };
    const one = await run(false), all = await run(true);
    P.pieceBytes = 0; P.pipelinePieces = undefined;
    console.log('      one at a time:', JSON.stringify(one.t).slice(0, 300)); console.log('      all at once:', JSON.stringify(all.t).slice(0, 300));
    // the speed can't show here: every simulated device computes on one thread and device-to-device
    // links have no delay; live, the trips between pieces overlap
    check(one.r.text === wantP && all.r.text === wantP && all.t.direct && all.t.pieces_together === true && all.t.prompt_pieces === one.t.prompt_pieces && one.t.prompt_pieces > 3,
      `a prompt in many pieces goes out all at once, same words (${one.t.prompt_pieces} pieces; ${one.t.open_s} s one at a time -> ${all.t.open_s} s, ${one.t.prompt_words} words in pieces of 3)`);
    if (process.env.ONLY_PIECES) { console.log(fails ? `${fails} FAILED` : 'ONLY PIECES: PASS'); killMeet(); process.exit(fails ? 1 : 0); }
  }
  // 12-02 (live: the first link attempt failed as 4 parts started; three went the host's way "still
  // opening"): the first attempt fails, every part waits for the next one and goes direct
  if (DIRECT && !process.env.ONLY_PIECES) {
    const P = people.private; P._dropPrivate(); P.failNextOpen = 1;
    const qs = Object.entries(ref), ev0 = events.length;
    const rs = await Promise.all([0, 1, 2].map((i) => ask('private', qs[i][0])));
    const ts = events.slice(ev0).filter((e) => e.event === 'private_timing' && e.who === 'private');
    const directN = ts.filter((t) => t.direct).length;
    check(rs.every((r, i) => r.text === qs[i][1]) && ts.length === 3 && directN >= 2,
      `the first link attempt fails as 3 questions start together: the others wait for the next one and go direct (${directN} of ${ts.length} direct${ts.find((t) => !t.direct) ? ', why not: ' + ts.find((t) => !t.direct).why_not_direct : ''})`);
  }
  // 11-29 (live: Deep Brief's 4 parts at once never finished on the private path): 4 private
  // questions at once, from one asker, all finish with the right words
  {
    const qs = Object.entries(ref); const four = [qs[0], qs[1], qs[2], qs[0]];
    const t0 = Date.now(), ev0 = events.length;
    let rs;
    try { rs = await Promise.race([Promise.all(four.map(([p]) => ask('private', p))), sleep(240000).then(() => null)]); }
    catch (e) { if (process.env.DEBUG4) for (const e2 of events.slice(ev0 - 40)) if (!/^(device_progress|contribute_status)$/.test(e2.event)) console.log('      ev', e2.who, JSON.stringify(e2).slice(0, 200)); throw e; }
    if (process.env.DEBUG4) for (const e of events.slice(ev0)) if (!/^(say|device_progress|contribute_status)$/.test(e.event)) console.log('      ev', e.who, JSON.stringify(e).slice(0, 220));
    const okAll = rs && rs.every((r, i) => r.text === four[i][1]);
    if (globalThis.NDC_EVICTED && globalThis.NDC_EVICTED.length) console.log('      conversations dropped on devices:', JSON.stringify(globalThis.NDC_EVICTED.slice(-8)));
    check(okAll, `4 private questions at once all finish with the right words (${rs ? ((Date.now() - t0) / 1000).toFixed(0) + ' s' : 'HUNG for 4 min'})`);
    if (rs && !okAll) rs.forEach((r, i) => { if (r.text !== four[i][1]) console.log(`  DIFF (4 at once #${i}) ${JSON.stringify(r.text)}`); });
  }
  const textAsks = events.filter((e) => e.event === 'chat_ask' && e.who === 'laptop').length - asksBefore;
  check(textAsks === 4, `the host got text only from the plain asker and the phone without its kit (${textAsks} text questions: 3 plain + 1)`);
  if (PHONE) {
    check(steps > 0 && mism === 0, `phone copy picked the same word as the full output layer every time (${steps} words, ${mism} different)`);
    console.log(`      rare finalists fetched: ${phoneStats.rare} (in ${rowFetches} fetches of ${rowsFetched} rows with decoys); phone output step ${(nextMs / Math.max(1, steps)).toFixed(0)} ms a word here`);
  }
  if (DIRECT) check(hostSteps === 0, `the private asker talked to the chain directly: the host handled ${hostSteps} of its steps`);
  else console.log(`      (host carries layers here: private steps went through the host: ${hostSteps})`);
  const wpsPlain = words.plain / secs.plain, wpsPrivate = words.private / secs.private;
  console.log(`      speed with ${2 * DELAY} ms round trips: plain ${wpsPlain.toFixed(2)} words/s, words-stay-local ${wpsPrivate.toFixed(2)} words/s (${(100 * (wpsPrivate / wpsPlain - 1)).toFixed(0)}%)`);
  // chain mode is the only way (11-27): it must really have run, never fallen back
  { const on = events.filter((e) => e.event === 'chain_on').length, off = events.filter((e) => e.event === 'chain_off' && !/^test:/.test(e.why || ''));   // (the recovery test turns it off on purpose)
    console.log(`  chain mode: ${on && !off.length ? 'used, no fallback' : 'NOT USED' + (off.length ? ' (' + off[0].why + ')' : '')}`);
    if (!on || off.length) fails++; }
  check(wpsPrivate > 0, 'measured');
} catch (e) { console.log('FAIL ' + (e.stack || e.message)); fails++; }
for (const c of Object.values(people)) { try { c.stop(); } catch (e) {} }
killMeet();
console.log(fails ? `${fails} FAILED` : 'WORDS STAY LOCAL: ALL PASS');
setTimeout(() => process.exit(fails ? 1 : 0), 500);
