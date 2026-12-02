// The friends app on the page host (11-27, Butch: "port now"). The app (mesh/friends_ui.py: chats,
// projects, Scout the fox, Deep Brief, the gear and map pages) is unchanged; it used to ask
// the Python host for five things. This module answers them from the page itself:
//
//   POST /jobs, GET /jobs/<id>, /cancel, /revise  -> answers by the crew (Contributor.chat), by
//                                                   Scout on this device, or a Deep Brief run here
//   POST /scout/plan                             -> Scout or the crew (the same routing rule)
//   GET  /friends/status                         -> the app's network summary, from the meeting point
//   startWorkerPage (Contribute my device)       -> Contributor.contribute(): host or device by lease
//   /device/identify, /probe/report              -> the old host when it's up, else a local guess
//
// A small classic script in the page (export_page.py APP) catches those requests first and
// waits here until the network is up.
import { Contributor, privateCrewOf, scoutRoute } from './contribute.mjs';
import { loadEdges, savedPhoneKit, makePhoneEdges, hubEdges, makeQ4Scorer, makeQ4ScorerGL } from './pagehost.mjs';
import { makeTokenizer, chatPrompt, promptFor, REPLY_PREFIX } from './scout_tok.js';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ICE = [{ urls: 'stun:stun.cloudflare.com:3478' }];
const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { 'Content-Type': 'application/json' } });
const ls = { get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} } };

function deviceId() {
  let id = ls.get('qm_dev') || '';
  if (!/^[a-z0-9]{6,20}$/.test(id)) { id = Math.random().toString(36).slice(2, 12); ls.set('qm_dev', id); }
  return id;
}
const UA = navigator.userAgent || '';
const mobile = /iPhone|iPad|Android|Mobile/i.test(UA) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(UA));
// 12-01 (Butch: "i dont want people thinking this site broke their device"): a page that stops
// responding for over a second is written down (how long, while visible or not), so a freeze
// shows up in diagnostics instead of only in someone's hand
// (a page that was hidden in between, e.g. Safari in the background, is paused, not stalled)
export const stallWatchers = [];
{ let last = performance.now(), shownAt = 0;
  const doc = typeof document !== 'undefined' ? document : null;
  if (doc) doc.addEventListener('visibilitychange', () => { shownAt = performance.now(); });
  setInterval(() => { const now = performance.now(), late = now - last - 1000, from = last; last = now;
    if (late > 1000 && !(doc && doc.hidden) && shownAt < from) {
      (window.NDC_LOG ||= []).push({ event: 'page_stall', secs: +(late / 1000).toFixed(1), mobile, t: Date.now() });
      for (const f of stallWatchers) { try { f(late, from, now); } catch (e) {} }
    } }, 1000); }
// the phone graphics pass, switched off for good on this device the first time the page stalls
// while it is running (a stall that overlaps a pass, or starts within 2 s of one)
export function guardPhoneGpu(inner) {
  let off = false, busy = 0, lastEnd = 0;
  const sc = async (n) => {
    if (off) return null;                                     // null: the phone does this word on its processor
    busy++;
    try { return await inner(n); } finally { busy--; lastEnd = performance.now(); }
  };
  stallWatchers.push((late, from) => {
    if (off || !(busy > 0 || from - lastEnd < 2000)) return;
    off = true;
    try { localStorage.setItem('ndc_gpu_phone', `no:the page stalled ${(late / 1000).toFixed(1)} s while the graphics chip picked words`); } catch (e) {}
    (window.NDC_LOG ||= []).push({ event: 'phone_gpu_off', secs: +(late / 1000).toFixed(1), t: Date.now() });
  });
  return Object.assign(sc, { gl: inner.gl, guarded: true });
}
function deviceName() {
  const saved = ls.get('qm_name'); if (saved) return saved.slice(0, 40);
  if (/iPhone/.test(UA)) return 'iPhone';
  if (/iPad/.test(UA) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(UA))) return 'iPad';
  if (/Android/.test(UA)) return 'Android';
  if (/Macintosh/.test(UA)) return 'Mac';
  if (/Windows/.test(UA)) return 'PC';
  return 'computer';
}

export async function startApp({ code = '', page: pageIn = null, makeContributor = null } = {}) {
  const page = pageIn || await import('/shader.js');   // tests pass their own
  let uiSay = () => {};
  const say = (t) => { try { uiSay(t); } catch (e) {} };
  const kitLoad = { pct: null, done: false };   // 12-02: the first-run kit download, for the answer's own progress line
  const gpuDevice = async () => {
    try {
      const a = navigator.gpu && await navigator.gpu.requestAdapter();
      if (!a) return null;
      return await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize } });
    } catch (e) { return null; }
  };
  const need = (r) => { if (!r.ok) throw new Error(`${r.url.split('?')[0]}: HTTP ${r.status}`); return r.json(); };
  const hostKit = async (which = 'default', { gpu = true } = {}) => {
    const mf = (u, o) => fetch(which && which !== 'default' ? u + (u.includes('?') ? '&' : '?') + 'model=' + encodeURIComponent(which) : u, o);
    const [model, tokData] = await Promise.all([mf('/host/model').then(need), mf('/host/tokenizer.json').then(need)]);
    const edges = await loadEdges('', mf, gpu ? await gpuDevice() : null, { model: model.model_id });
    const engine = page.hasWebGPU() ? page.createEngine : page.createCpuEngine;
    return { model, edges, tok: makeTokenizer(tokData), chatPrompt: promptFor(model),
             makeLocal: (a, b) => engine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }) };
  };
  // words stay on this device: computers run the first and last step; phones too, by default
  // (12-01, Butch: "i thought all that was fixed?" -- phones were opt-in with no way to opt in, so
  // every phone sent its crew questions to the host as text). ndc_phone_words=0 turns it off.
  const phoneWords = ls.get('ndc_phone_words') !== '0';
  const phoneKit = async ({ lookups = true } = {}) => {
    const model = await fetch('/host/model').then(need);
    const tok = makeTokenizer(await fetch('/host/tokenizer.json').then(need));
    const tKit = performance.now(); let fetched = false;
    const kit = await savedPhoneKit(model.model_id, { onProgress: (g, t) => { fetched = true; kitLoad.pct = t ? Math.round(100 * g / t) : 0; say(`getting ready to keep your words on this device: ${kitLoad.pct}% (once)`); } });
    // 11-29: the 4-bit pass on the graphics chip when there is one (~15 ms a word vs ~230 ms in JS)
    let scorer = null;
    // 12-01 (Butch: the iPad's home screen froze; its log showed this WebGPU pass, not WebGL):
    // phones and tablets pick words on the processor until a real older iPhone/iPad is measured
    // with no stalls; ndc_gl=force turns the graphics passes back on for that test
    // 12-01 (Butch: "do all 3"): back on for phones, with a safety net: a phone whose page stalls
    // over a second while this pass runs switches to the processor at once and remembers it
    // (ndc_gpu_phone = 'no:...'; the processor took ~1.5 s a word with Deep Brief's 4 parts)
    const phoneGpuNo = mobile && String(ls.get('ndc_gpu_phone') || '').startsWith('no') && ls.get('ndc_gl') !== 'force';
    if (!phoneGpuNo) {
      try { const dev = await gpuDevice(); if (dev) scorer = await makeQ4Scorer(dev, kit.head); } catch (e) { scorer = null; }
    }
    // 12-01: no WebGPU (Safari before iOS 26): the same pass in WebGL2 (measured live: the iPad spent
    // 130-240 ms a word on this step on its processor)
    // a page the browser closed while this was setting up (memory) skips it from then on, like the kit
    // 12-01 (Butch: the iPad's home screen froze for a minute after a Deep Brief): one WebGL draw
    // scores all 151k words; on an iPhone/iPad the page shares the graphics chip with the home
    // screen, and the gain measured live was small (~125 vs 126-238 ms a word). Phones and tablets
    // stay on the processor; ndc_gl=force turns it back on for testing.
    const glWas = ls.get('ndc_gl') || '';
    if (!scorer && (glWas === 'force' || (!mobile && (glWas === '' || glWas === 'ok')))) {   // WebGL stays off on phones (one huge draw)
      ls.set('ndc_gl', 'trying');
      try { const sc = makeQ4ScorerGL(kit.head); await sc(new Float32Array(kit.head.H)); scorer = Object.assign(sc, { gl: true }); if (glWas !== 'force') ls.set('ndc_gl', 'ok'); say('picking words on this device\'s graphics chip (WebGL)'); }
      catch (e) { scorer = null; ls.set('ndc_gl', 'no:' + String(e && e.message || e).slice(0, 80)); }
    }
    if (scorer && mobile) scorer = guardPhoneGpu(scorer);
    // 12-01: where the kit came from and what picks words, for diagnostics (no guessing next time)
    (window.NDC_LOG ||= []).push({ event: 'phone_kit', from: fetched ? 'downloaded' : 'saved', secs: +((performance.now() - tKit) / 1000).toFixed(1),
                                   scorer: scorer ? (scorer.gl ? 'webgl' : 'webgpu') : 'processor', mobile: !!mobile });
    return { tok, chatPrompt: promptFor(model), edges: makePhoneEdges({ ...kit, scorer, lookups }) };
  };
  // 11-29 (Butch: a first question waited ~1.75 min while a computer downloaded the full 1.2 GB
  // first/last step): a computer whose full copy isn't saved yet asks with the compact kit from
  // the site (~340 MB, same words), and saves the full copy in the background for next time
  const fullSaved = async (id) => {
    try { const ch = await caches.open('ndcjf-edges-v1'); return (await ch.keys()).some((k) => k.url.includes('/edges/' + encodeURIComponent(id) + '/')); }
    catch (e) { return false; }
  };
  const computerKit = async (which) => {
    if (which && which !== 'default') return hostKit(which, { gpu: true });
    const model = await fetch('/host/model').then(need);
    if (await fullSaved(model.model_id)) return hostKit(which, { gpu: true });
    const kit = await phoneKit({ lookups: false });
    // the exact copy downloads in the background; once it's saved, the next question uses it
    hubEdges(model.model_id, '', fetch).then(() => { if (c.askKitP && !c.fleet) c.askKitP = hostKit(which, { gpu: true }); }).catch(() => {});
    return kit;
  };
  // a phone tries once and remembers, like Scout: free storage first; a page the browser closes
  // while the kit loads is remembered as a no. A phone that can't keeps asking, as text, and the
  // question's progress line says so plainly (never silently)
  const phoneKitSafe = async () => {
    const was = ls.get('ndc_kit_phone') || '';
    if (was.startsWith('no')) throw Object.assign(new Error(was.slice(3)), { noKit: true });
    if (!was) {
      let est = null; try { est = navigator.storage && navigator.storage.estimate ? await navigator.storage.estimate() : null; } catch (e) {}
      if (est && est.quota && est.quota - (est.usage || 0) < 0.8e9) { ls.set('ndc_kit_phone', 'no:not enough free storage on this phone'); throw Object.assign(new Error('not enough free storage on this phone'), { noKit: true }); }
      ls.set('ndc_kit_phone', 'no:the browser closed the page while this phone got ready');   // replaced when it's ready
    }
    // 12-01 (measured live, iPad Deep Brief: with lookups 1,124 ms a word on the phone, 521 rare
    // words looked up in 160; without them 126-238 ms, and the brief read well): a phone writes rare
    // words from its 4-bit copy and never looks rows up; common words (nearly all) stay exact
    try { const kit = await phoneKit({ lookups: false }); ls.set('ndc_kit_phone', 'ok'); return kit; }
    catch (e) { if (!was) ls.set('ndc_kit_phone', 'no:' + String(e && e.message || e).slice(0, 80)); throw Object.assign(e, { noKit: true }); }
  };
  const askKit = mobile ? (phoneWords && !String(ls.get('ndc_kit_phone') || '').startsWith('no') ? phoneKitSafe : null) : computerKit;
  const phoneAsText = () => mobile ? (!phoneWords ? 'turned off on this phone' : String(ls.get('ndc_kit_phone') || '').startsWith('no') ? String(ls.get('ndc_kit_phone')).slice(3) : '') : '';
  // 11-29: an invite link with ?ref= remembers the friend who shared it (their credit comes when
  // this device first helps); never this device itself
  try { const ref = new URLSearchParams(location.search).get('ref'); if (ref && /^[A-Za-z0-9_-]{4,40}$/.test(ref) && !ls.get('ndc_ref') && ref !== ls.get('qm_dev')) ls.set('ndc_ref', ref); } catch (e) {}
  // the kit starts loading when someone clicks into the question box, not when they press send
  window.NDC_PREFETCH = () => {
    try { if (askKit && !c.askKitP && !c.fleet) { c.askKitP = askKit(c.model); c.askKitP.catch(() => { c.askKitP = null; }); } } catch (e) {}
  };
  const crewCode = ls.get('ndc_private') || '';
  const privateCrew = crewCode ? await privateCrewOf(crewCode) : '';
  let owner = new URLSearchParams(location.search).get('owner') || '';
  if (owner) ls.set('ndc_owner', owner); else owner = ls.get('ndc_owner') || '';
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const c = (makeContributor || ((o) => new Contributor(o)))({ meetUrl: `${proto}//${location.host}/meet`, crewUrl: `${location.origin}/crew`, model: 'default', privateCrew, askKit,
                              dev: deviceId(), name: deviceName(), code, owner, ice: ICE, page, hostKit, contribute: false, say,
                              log: (e) => { (window.NDC_LOG = window.NDC_LOG || []).push(e); if (window.NDC_LOG.length > 500) window.NDC_LOG.shift(); } });
  if (!c.start) throw new Error('bad contributor');
  window.NDC = c;
  // 11-27: every 15 s this page tells the meeting point its last events (role, host, links),
  // so a device that's stuck can be diagnosed from anywhere
  // 12-02: the host's crew changes too (links off/on, re-plans, answers continued), or a Deep Brief
  // that slows down can't say why from the log
  const TIMED = ['private_timing', 'brief_phase', 'phone_kit', 'page_stall', 'phone_gpu_off', 'chain_off', 'chain_retry', 'chain_on',
                 'chat_ready', 'health_failed', 'answer_continued', 'speed_measured', 'plan', 'upgrade_start', 'upgraded', 'upgrade_reverted', 'upgrade_failed', 'worker_hello', 'worker_lost', 'probe_failed', 'chain_signal_dropped'];
  const diag = () => {
    try {
      const L = window.NDC_LOG || [];
      fetch('/diag', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dev: c.dev, name: c.name,
        state: { role: c.role, host: c.meet && c.meet.host, crew: c.crew, contributing: c.contributing, fleet: c.fleet ? c.fleet.status : null,
                 link: !!c.link, ua: UA.slice(0, 80), code },
        events: L.slice(-40).map((e) => { const o = { ...e }; delete o.facts; return JSON.stringify(o).slice(0, 300); }),
        // 12-01: timings kept apart (pings and other chatter push them out of the last 40)
        timing: L.filter((e) => TIMED.includes(e.event) || (e.event === 'diag' && /chain link|graphics chip for layers|prompt words read|gpu profile/.test(e.msg || ''))).slice(-40).map((e) => JSON.stringify(e).slice(0, 300)) }) }).catch(() => {});
    } catch (e) {}
  };
  setInterval(diag, 60000)  /* 11-28: was 15 s (Cloudflare's daily limit) */; setTimeout(diag, 3000);
  await c.start();

  // -- Contribute my device: the app's setup screen reads the device's own messages ----------
  let announced = false;
  setInterval(() => {
    if (c.role === 'host' && c.fleet && c.fleet.status === 'ready' && !announced) {
      announced = true;
      say('layers 0:0 ready on this device (this device hosts the crew)');
    }
    if (c.role !== 'host') announced = false;
  }, 2000);
  window.NDC_PAGEHOST = {
    startWorkerPage({ say: appSay }) {
      // the app's own say, wrapped once (11-27: a wrapper that called itself overflowed the stack
      // on every device message and broke every device's link)
      uiSay = (t) => { (window.NDC_LOG = window.NDC_LOG || []).push({ event: 'say', t: String(t).slice(0, 160) }); appSay(t); };
      c.say = uiSay;
      const s = uiSay;
      ls.set('ndc_contributing', '1');
      c.contribute();
      s('connected to coordinator');
      // a device the crew doesn't need for layers helps (keeps pieces, checks math): tell the app
      setTimeout(() => { if (c.role === 'device' && !(window.NDC_LOG || []).some((e) => e.event === 'contribute_linked')) s('no free seat: helping by keeping layer pieces for others'); }, 90000);
      return { name: c.name };
    },
  };

  // -- Scout on this device (computers with a graphics chip), when the network offers Scout --
  let scoutP = null;
  const getScout = () => {
    if (!scoutP) scoutP = (async () => {
      if (!navigator.gpu) throw new Error('no Scout on this device');
      // 11-29 (Butch: turn on Scout for capable phones; decision #178): a phone tries once and
      // remembers: enough free storage to keep Scout, the memory test proving the room, then a
      // speed check. A tab the browser closes during the test is remembered as a no.
      const phoneWas = mobile ? (ls.get('qm_scout_phone') || '') : '';
      if (mobile && phoneWas.startsWith('no')) throw new Error(phoneWas.slice(3) || 'Scout does not fit this phone');
      if (mobile && !phoneWas) {
        let est = null; try { est = navigator.storage && navigator.storage.estimate ? await navigator.storage.estimate() : null; } catch (e) {}
        if (est && est.quota && est.quota - (est.usage || 0) < 2.5e9) { ls.set('qm_scout_phone', 'no:not enough free storage to keep Scout'); throw new Error('not enough free storage for Scout'); }
        ls.set('qm_scout_phone', 'no:the browser closed the page during the memory test');   // replaced when the test ends
      }
      const info = await (await fetch('/scout/local/info?kind=' + (mobile ? 'phone' : 'computer'), { cache: 'no-store' })).json();
      if (!info.available) throw new Error(info.why || 'no Scout here');
      // 11-28: only with room proven by the memory test (every byte read back); a contributing
      // device already proved it and set the room aside from the crew
      let prior = null;
      try { prior = JSON.parse(localStorage.getItem('qm_scout_local') || 'null'); } catch (e) {}
      if (!(prior && prior.ok && prior.need_mb >= info.need_mb)) {
        const ad = await navigator.gpu.requestAdapter();
        if (!ad) throw new Error('no graphics chip for Scout');
        const dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } });
        try {
          // the test counts in 64 MB steps: ask for a whole number of steps at or above the need
          const want = Math.ceil(info.need_mb / 64) * 64;
          const r = await page.memorySpike(dev, want, () => {});
          if (r.tested_mb < info.need_mb) {
            if (mobile) ls.set('qm_scout_phone', `no:Scout needs ${info.need_mb} MB; this phone held ${r.tested_mb} MB`);
            throw new Error(`Scout needs ${info.need_mb} MB; this device held ${r.tested_mb} MB`);
          }
        } finally { dev.destroy(); }
      }
      const sc = await page.startLocalScout({ info, say: () => {} });
      if (mobile && phoneWas !== 'ok') {          // fast enough to be worth it on this phone?
        let n = 0; const t0 = performance.now();
        await sc.generate([{ role: 'user', content: 'Say hello in five words.' }], 8, () => { n++; });
        const ms = (performance.now() - t0) / Math.max(1, n);
        if (ms > 2 * (info.max_ms_per_token || 125)) { ls.set('qm_scout_phone', `no:Scout ran ${Math.round(ms)} ms a word on this phone`); throw new Error('Scout is too slow on this phone'); }
        ls.set('qm_scout_phone', 'ok');
      }
      return sc;
    })().catch((e) => { scoutP = null; scoutDown = true; throw e; });
    return scoutP;
  };
  let scoutDown = !navigator.gpu || (mobile && String(ls.get('qm_scout_phone') || '').startsWith('no'));

  // -- jobs ------------------------------------------------------------------------------
  const JOBS = new Map();
  // 11-29 (Butch: jobs should survive leaving the page): jobs run in this page (that's how words stay
  // on the device), so a closed tab can't keep computing. Instead each job's progress is saved
  // here as it goes (the request, Deep Brief's finished parts, the words written so far) and an
  // unfinished job picks up where it left off when the page opens again.
  const JOB_KEY = 'ndc_jobs';
  const saveJobs = () => {
    try {
      const keep = [...JOBS.values()].filter((j) => j.body && !j.cancelled && (j.status === 'queued' || j.status === 'processing' || Date.now() - (j.doneAt || 0) < 600000))
        .map((j) => ({ id: j.id, mode: j.mode, body: j.body, status: j.status, text: j.text, ckpt: j.ckpt || null, t0: j.t0, doneAt: j.doneAt || 0, error: j.error, model: j.model }));
      ls.set(JOB_KEY, JSON.stringify(keep.slice(-20)));
    } catch (e) {}
  };
  setInterval(() => { if ([...JOBS.values()].some((j) => j.status === 'queued' || j.status === 'processing')) saveJobs(); }, 3000);
  if (window.addEventListener) window.addEventListener('beforeunload', (e) => {
    saveJobs();
    if ([...JOBS.values()].some((j) => j.status === 'processing')) { e.preventDefault(); e.returnValue = ''; }
  });
  let seq = 0;
  const crewModel = () => 'Qwen3-30B-A3B';
  const newJob = (mode) => { const j = { id: `p${Date.now().toString(36)}${(seq++).toString(36)}`, t0: Date.now(), mode, status: 'queued', text: '', model: '', error: '', queue_position: 0, progress: '', cancelled: false }; JOBS.set(j.id, j); return j; };
  // 12-02 (Butch, alpha: "long as theres a loading bar and verbiage for first run"): a first question on
  // a new device waits ~a minute while the kit that keeps its words private downloads; the answer's
  // own line says so, with how far along it is
  const kitLine = () => `First time on this device: getting it ready to keep your words private${kitLoad.pct != null ? `, ${kitLoad.pct}%` : ''}. About a minute, only once.`;
  const crewAsk = async (j, messages, maxTokens, onText) => {
    if (j.cancelled) throw new Error('cancelled');
    // 11-29 (Butch, iPhone: a question "failed since the crew isn't ready yet"): wait for the crew
    // (up to 15 minutes) instead of failing, and say so
    const crewReady = () => {           // not known yet (the list hasn't loaded): don't wait on it
      const list = crewsSeen.crews || []; if (!list.length) return true;
      const m = list.find((x) => x.crew === c.crew) || list[0]; return !!(m && m.host && m.host.ready);
    };
    if (!crewReady()) {
      const was = j.progress;
      for (let i = 0; i < 180 && !crewReady() && !j.cancelled; i++) {
        j.progress = 'Waiting for the crew to get ready';
        await new Promise((ok) => setTimeout(ok, 5000));
        if (i % 3 === 2) await pollCrews();
      }
      j.progress = was;
    }
    const why = phoneAsText() || (c.wordsAsText || '');
    if (why) { j.privacy = 'text'; j.progress = `This phone sends your question to the crew's host as text (${why})`; }
    else if (c.askKitP && !kitLoad.done) {
      const was = j.progress;
      const tick = setInterval(() => { j.progress = kitLine(); j.kit_pct = kitLoad.pct; }, 400);
      j.progress = kitLine(); j.kit_pct = kitLoad.pct;
      try { await c.askKitP; kitLoad.done = true; } catch (e) {} finally { clearInterval(tick); j.progress = was; j.kit_pct = null; }
    }
    const out = await c.chat(messages, { maxTokens, onText: (w, all) => { if (!j.cancelled && onText) onText(all); },
                              onRestart: () => { if (onText) onText(''); }, onQueued: (n) => { j.queue_position = n; } });
    // 11-28 (live: a Deep Brief finished with nothing on screen): the finished answer is what
    // counts, not whatever the stream last left behind (a restart clears it)
    if (!j.cancelled && onText && out) onText(out);
    return out;
  };
  const stripThink = (t) => String(t || '').replace(/<think>[\s\S]*?(<\/think>|$)/g, '').trim();

  async function runLight(j, messages, maxTokens) {
    try {
      const sc = await getScout();
      j.status = 'processing'; j.model = sc.model + ' · on this device';
      let all = '';
      await sc.generate(messages, maxTokens, (w) => { all += w; j.text = all; }, () => j.cancelled);
      return;
    } catch (e) { /* no Scout here: the crew answers, briefly */ }
    j.model = crewModel();
    await crewAsk(j, messages, Math.min(maxTokens, 500), (all) => { j.status = 'processing'; j.text = all; });
  }

  // Deep Brief in the page (mesh/deepbrief.py, same prompts): plan the parts, answer them in
  // waves at once through the crew, write one brief
  // 11-29 (Butch: "deep brief needs work"; live it took ~9 min): one wave of 4, shorter parts, a
  // tighter brief: about half the crew work
  const WAVE = 4, PLAN_TOKENS = 160, FACTS_CHARS = 360;
  // 12-01 (Butch: "add a button under deep brief for effort, with the shorter word option as
  // default"): Short writes shorter parts and a tighter brief (about a third less crew work)
  const EFFORT = {
    short: { part: 180, brief: 600, partWords: 110, answerWords: 140, nextSent: '1-3', bullets: '3' },
    full:  { part: 260, brief: 900, partWords: 160, answerWords: 200, nextSent: '2-4', bullets: '3-5' },
  };
  // 11-30 (Butch: "forecasts out 3 more prompts the user will likely ask and loads it into one
  // brief"): the crew predicts the questions people ask next, as an expert who has helped many
  // people with the same request (trial on the live crew, scripts/predict_trial.mjs: practical
  // next steps; asking for "their next questions" plainly drifted, e.g. to an interviewer's)
  const PLAN_PROMPT = (req) => `You're an expert who has helped hundreds of people with requests like this one: "${req}"\nOnce people get the answer, what 3 questions do they almost always ask next? Most common first. Write each as the person would ask it, about their own situation. If one short direct answer fully covers the request (a quick fact, a simple question, a short how-to), list only: 1. Answer it directly.${REPLY_PREFIX}The questions people ask next:\n1.`;
  const NEXT_PROMPT = (req, facts) => `You're an expert helping someone with this request: "${req}"\nThey now know this:\n${facts}\n\nHaving read that, what 2-3 questions would they ask next? Questions they haven't had answered yet, about their own situation, most likely first. Write each as the person would ask it.${REPLY_PREFIX}What they'll ask next:\n1.`;
  const ANSWER_PART = 'Answer their request itself, directly and completely: the concrete answer they came for.';
  const askNext = (q) => `Answer the question they will ask next: "${q}"`;
  const BLIND_SPOT = "What would an experienced expert flag about this request that the person hasn't asked about or likely hasn't thought of? Give the 3-5 that matter most (risks, costs, timing, rules, smarter alternatives), each with one line on why and what to do.";
  const PART_RULES = (E) => `Answer only your part, concretely (names, numbers, ranges where you know them). Only name real places, businesses and airports you are sure of. Where a detail about the person is missing, assume something sensible and say so in a few words. Under ${E.partWords} words. Then end with a line 'KEY FACTS:' followed by 2-3 short lines the rest of the plan must know.`;
  const BRIEF_ONE = (req, facts, E) => `The person asked:\n\n${req}\n\nWhat was worked out for them, part by part (key facts), including answers to the questions they're likely to ask next:\n\n${facts}\n\nWrite their answer as ONE well-reasoned piece, the way an expert who did all this work would answer them: answer exactly what they asked first, then answer the questions they'll ask next before they have to ask. Never mention parts, research or waves. Resolve conflicts. Only real places you are sure of. Exactly these sections:\n## The answer\n(the direct answer to what they asked, what to do and why; under ${E.answerWords} words)\n## What you'll ask next\n(each likely next question in bold, then its answer in ${E.nextSent} sentences)\n## Things you didn't ask about\n(${E.bullets} bullets from the expert research, each with what to do)\n## Decisions left to you\n(2-4 numbered choices only the person can make, each with the default assumed). Keep it consistent.`;
  const parseList = (text, cap = 6) => {
    let t = stripThink(text); if (!t.trimStart().startsWith('1.')) t = '1.' + t;
    const out = [], seen = new Set();
    for (const m of t.matchAll(/^\s*\d+\.\s*(.+)$/gm)) {
      const clean = m[1].replace(/[*_`#]/g, '').trim().replace(/^["“”']+|["“”']+$/g, '').trim();
      if (clean.length < 6 || seen.has(clean.toLowerCase())) continue;
      seen.add(clean.toLowerCase());
      const mm = clean.match(/^([^:\-–—]{2,60}?)\s*[:\-–—]\s+(.+)$/);
      out.push([(mm ? mm[1] : clean.slice(0, 50)).trim().replace(/\.$/, ''), clean.slice(0, 500)]);
    }
    return out.slice(0, cap);
  };
  const splitFacts = (text) => {
    const t = stripThink(text), m = t.match(/\n\s*\**\s*KEY FACTS\s*:?\**\s*:?/i);
    if (!m) return [t, t.slice(0, FACTS_CHARS)];
    return [t.slice(0, m.index).trim(), (t.slice(m.index + m[0].length).trim() || t).slice(0, FACTS_CHARS)];
  };
  const partPrompt = (req, q, carried, E) => `The person asked:\n\n${req}\n\n---\nYour part: ${q}\n\n` + (carried ? `Already worked out (use it, don't redo it):\n${carried}\n\n` : '') + PART_RULES(E);

  async function deepBrief(j, messages, change = '', effort = 'short') {
    const E = EFFORT[effort] || EFFORT.short;
    j.effort = EFFORT[effort] ? effort : 'short';
    const ctx = messages.slice(0, -1);
    let request = stripThink(String(messages[messages.length - 1].content || ''));
    if (change) request += `\n\nUpdate from the person: ${change}`;
    j.model = crewModel(); j.status = 'processing';
    const ck = j.ckpt = j.ckpt || {};                  // saved progress (picks up after a reload)
    j.progress = ck.topics ? 'Picking up where it left off…' : 'Step 1 of 4: working out what you’ll want to know…';
    if (!ck.topics) ck.v = 2;                          // 11-30: topics are predicted next questions
    // 12-01 (Butch: "really slow" on the iPad; measure first): how long each phase takes
    let tPhase = Date.now();
    const phase = (name) => { (window.NDC_LOG ||= []).push({ event: 'brief_phase', phase: name, effort: j.effort, secs: +((Date.now() - tPhase) / 1000).toFixed(1), parts: (ck.parts || []).length }); tPhase = Date.now(); };
    let topics = ck.topics || parseList(await crewAsk(j, [{ role: 'user', content: PLAN_PROMPT(request.slice(-3000)) }], PLAN_TOKENS));
    phase('plan');
    ck.topics = topics; saveJobs();
    // 11-28 (Butch: "a 4 part answer.. not sure why for my prompt"): a request one answer covers
    // gets one answer, not research parts and a brief
    if (topics.length < 2) {
      j.progress = 'The crew is answering…';
      j.text = '';
      await crewAsk(j, messages, 900, (all) => { j.text = all; });
      j.deep = { messages, parts: [] };
      return;
    }
    const parts = ck.parts = ck.parts || [];
    const wave = async (list, carried, label) => {
      const todo = list.filter(([title]) => !parts.some((p) => p.title === title));   // finished before a reload: kept
      if (!todo.length) return;
      j.progress = label;
      const one = async ([title, q]) => {
        try { const text = await crewAsk(j, ctx.concat([{ role: 'user', content: partPrompt(request, q, carried, E) }]), E.part); if (text) { parts.push({ title, text }); saveJobs(); return true; } }
        catch (e) { (window.NDC_LOG ||= []).push({ event: 'deep_part_failed', title: String(title).slice(0, 60), error: String(e && e.message || e).slice(0, 160) }); }
        return false;
      };
      const ok = await Promise.all(todo.map(one));
      // 11-29 (live: after a reload the remaining parts failed and the brief came out short): a
      // part that failed is tried once more before the brief is written
      const again = todo.filter((t, i) => !ok[i]);
      if (again.length) { j.progress = `${label.split(':')[0]}: trying ${again.length} part${again.length > 1 ? 's' : ''} again`; await Promise.all(again.map(one)); }
    };
    const facts = () => parts.map((p, i) => `${i + 1}. ${p.title}: ${splitFacts(p.text)[1]}`).join('\n');
    // wave 1: the answer itself, the 2 most likely next questions, what an expert would flag;
    // the third predicted question goes to wave 2 with whatever reading wave 1 brings up
    const asQ = ([t, q]) => [t, ck.v === 2 ? askNext(q) : q];
    const wave1 = [['The answer', ANSWER_PART]].concat(topics.slice(0, WAVE - 2).map(asQ), [['What you might not have thought of', BLIND_SPOT]]);
    const rest = topics.slice(WAVE - 2).map(asQ);
    // 12-02 (Butch: "what is a wave? why does it say out of 4.. but runs just 2 waves?"): plain steps, 4 in all
    await wave(wave1, '', `Step 2 of 4: answering ${wave1.length} parts side by side`);
    phase('wave 1');
    // 11-30 (Butch: wave 2 back, #179): the crew reads what wave 1 found and names what to work
    // out next on top of it (topics the plan named that didn't fit wave 1 go first); wave 2
    // answers those all at once, carrying wave 1's key facts
    if (parts.length && !ck.next) {
      j.progress = 'Step 3 of 4: reading those answers to see what’s still missing…';
      let next = [];
      try { next = parseList(await crewAsk(j, [{ role: 'user', content: NEXT_PROMPT(request.slice(-2000), facts().slice(0, 1800)) }], PLAN_TOKENS)); }
      catch (e) { (window.NDC_LOG ||= []).push({ event: 'deep_next_failed', error: String(e && e.message || e).slice(0, 160) }); }
      const seen = new Set(parts.map((p) => p.title.toLowerCase()));
      ck.next = rest.concat(next.map(asQ)).filter(([t]) => !seen.has(t.toLowerCase()) && seen.add(t.toLowerCase())).slice(0, WAVE);
      saveJobs();
      phase('reading wave 1');
    }
    if (ck.next && ck.next.length) { await wave(ck.next, facts().slice(0, 1800), `Step 3 of 4: filling in ${ck.next.length} more part${ck.next.length === 1 ? '' : 's'}`); phase('wave 2'); }
    if (!parts.length) throw new Error('no part finished');
    j.progress = 'Step 4 of 4: writing it all up as one answer…';
    const before = ck.brief || '';                     // words of the brief written before a reload
    j.text = before;
    await crewAsk(j, ctx.concat([{ role: 'user', content: BRIEF_ONE(request, facts(), E) + (before ? REPLY_PREFIX + before : '') }]),
      Math.max(60, E.brief - Math.round(before.length / 4)), (all) => { j.text = before + all; ck.brief = j.text; });
    phase('brief');
    j.deep = { messages, parts };
  }

  // 11-29 (Butch): links in a question are read first (the site fetches the page's readable text)
  // and their text goes along with the question. The crew remembers ~2,000 words, so each page
  // gets a share of ~4,000 characters (Scout on a device: ~1,500).
  const URLS = /https?:\/\/[^\s<>"')\]]+/g;
  async function withPages(j, messages, chars) {
    const last = messages[messages.length - 1];
    if (!last || last.role !== 'user') return messages;
    const urls = [...new Set(String(last.content).match(URLS) || [])].slice(0, 3);
    if (!urls.length) return messages;
    j.progress = urls.length > 1 ? `Reading the ${urls.length} pages you linked…` : 'Reading the page you linked…';
    const each = Math.floor(chars / urls.length);
    const pages = await Promise.all(urls.map(async (u) => {
      try {
        const r = await (await fetch('/read?url=' + encodeURIComponent(u), { cache: 'no-store' })).json();
        if (r.error) return `[${u}: couldn't read it (${r.error})]`;
        return `[Page: ${r.title || u} (${u})]\n${String(r.text || '').slice(0, each)}`;
      } catch (e) { return `[${u}: couldn't read it]`; }
    }));
    j.progress = '';
    const note = `Text of the page${urls.length > 1 ? 's' : ''} I linked:\n\n${pages.join('\n\n')}\n\nMy message:\n`;
    return messages.slice(0, -1).concat([{ ...last, content: note + last.content }]);
  }

  async function runJob(j, body) {
    j.body = { ...body, resume: false };
    let messages = (body.messages || []).slice(-24);
    try {
      messages = await withPages(j, messages, body.mode === 'light' ? 1500 : 4000);
      if (body.mode === 'light') await runLight(j, messages, Math.min(+body.max_tokens || 900, 900));
      else if (body.split) await deepBrief(j, messages, body.change || '', body.effort || 'short');
      else {
        j.model = crewModel();
        const before = body.resume ? (j.text || '') : '';   // carry on after a reload
        const msgs = before ? messages.slice(0, -1).concat([{ ...messages[messages.length - 1], content: messages[messages.length - 1].content + REPLY_PREFIX + before }]) : messages;
        await crewAsk(j, msgs, Math.max(40, Math.min(+body.max_tokens || 600, 1200) - Math.round(before.length / 4)), (all) => { j.status = 'processing'; j.text = before + all; });
      }
      if (!j.cancelled && !stripThink(j.text)) throw new Error('the crew finished but sent back no words');
      if (!j.cancelled) { j.status = 'ready'; j.progress = ''; j.doneAt = Date.now(); saveJobs(); }
      (window.NDC_LOG ||= []).push({ event: 'job_done', mode: body.split ? 'deep' : body.mode, chars: (j.text || '').length, secs: Math.round((Date.now() - j.t0) / 1000) });
    } catch (e) {
      if (!j.cancelled) { j.status = 'failed'; j.error = String(e && e.message || e); j.doneAt = Date.now(); saveJobs(); }
      (window.NDC_LOG ||= []).push({ event: 'job_failed', mode: body.split ? 'deep' : body.mode, error: j.error, secs: Math.round((Date.now() - j.t0) / 1000) });
    }
  }

  // -- the app's network summary (what /friends/status used to say) ------------------------
  let crewsSeen = { crews: [], at: 0 };
  let loadRound = null;          // the crew's current load: each device's bytes got / total
  const pollCrews = async () => {
    try { crewsSeen = await (await fetch('/crews', { cache: 'no-store' })).json(); } catch (e) {}
    // 11-29 (Butch: start the asking kit when they hit Contribute): a contributing computer gets
    // its kit as soon as its crew is ready (not during the layer download, which it would slow)
    try {
      const mine = (crewsSeen.crews || []).find((x) => x.crew === c.crew);
      if (c.contributing && mine && mine.host && mine.host.ready && window.NDC_PREFETCH) window.NDC_PREFETCH();
    } catch (e) {}
  };
  pollCrews(); setInterval(pollCrews, 20000)  /* 11-28: was 5 s */;
  function status(dev) {
    const crews = crewsSeen.crews || [];
    const mine = crews.find((x) => x.crew === (c.crew || 'net')) || crews[0] || null;
    const ready = !!(mine && mine.host && mine.host.ready) || (c.role === 'host' && c.fleet && c.fleet.status === 'ready');
    const online = crews.reduce((a, x) => a + x.devices, 0);
    // every device in this page's crew, as the host reports it (11-27: the friends bubble opens these)
    const gear = ((mine && mine.gear) || []).map((d) => ({ name: d.name + (d.host ? ' (hosting)' : ''), kind: d.kind, layers: d.layers && d.layers[1] > d.layers[0] ? d.layers : null,
      state: d.state, ms_per_layer: d.ms_per_layer, memory_mb: d.memory_mb, this: d.dev === c.dev, pool: 'crew' }));
    // the host's own words, said plainly (Butch 11-27: "dont care about 48 layers, devices have 7")
    const plain = (t) => !t ? '' : /not enough memory|waiting for devices|waiting for more/.test(t) ? 'waiting for more devices to join'
      : /first and last layer|loading the model’s/.test(t) ? 'starting up' : /loading layers|planning/.test(t) ? 'loading the model onto devices'
      : /dropped/.test(t) ? 'a device left, so the crew is reshuffling' : /faster chain/.test(t) ? 'switching to a faster setup' : 'getting ready';
    const phase = plain(mine && mine.host && mine.host.phase);
    // each loading device's share of its download and a time estimate (the app's crew card, with
    // the "first load takes a while" note: the Python host's _crew_loading)
    const rows = ((mine && mine.gear) || []).filter((d) => d.progress && d.progress.total).map((d) => ({ name: d.name, pct: Math.round(100 * d.progress.got / d.progress.total),
      eta_s: d.progress.rate > 1e4 ? Math.round((d.progress.total - d.progress.got) / d.progress.rate) : null, mb: Math.round(d.progress.got / 1e6), of_mb: Math.round(d.progress.total / 1e6) }));
    const etas = rows.map((r) => r.eta_s).filter((x) => x != null);
    // 11-29 (Butch: "the loading bar should be a combination of devices... not fill with the PC,
    // then start at zero again for the Mac"): one bar for the whole crew, by bytes. A device that
    // finished stays counted as done; the bar never goes backwards within one load.
    if (!mine || (mine.host && mine.host.ready)) { loadRound = null; }
    else {
      loadRound = loadRound || { devs: new Map(), shown: 0 };
      for (const d of mine.gear || []) {
        const was = loadRound.devs.get(d.dev);
        if (d.progress && d.progress.total) loadRound.devs.set(d.dev, { got: d.progress.got, total: d.progress.total });
        else if (was && d.layers) loadRound.devs.set(d.dev, { got: was.total, total: was.total });   // finished
      }
    }
    let crewPct = null;
    if (loadRound && loadRound.devs.size) {
      let got = 0, total = 0;
      for (const v of loadRound.devs.values()) { got += Math.min(v.got, v.total); total += v.total; }
      crewPct = Math.max(loadRound.shown, Math.round(100 * got / total));
      loadRound.shown = crewPct;
    }
    const loading = rows.length || crewPct != null ? { devices: rows, pct: crewPct != null ? crewPct : Math.round(rows.reduce((a, r) => a + r.pct, 0) / Math.max(1, rows.length)), eta_s: etas.length ? Math.max(...etas) : null } : null;
    const facts = c.facts || {};
    return {
      demo: false, at: Date.now() / 1000, status: c.fleet ? c.fleet.status : '',
      counts: { online, contributing: online, active: ready && mine && mine.host ? Math.min(online, mine.host.inFlight ? online : 0) : 0 },
      regions: [{ name: 'Home', spot: '', online, available: online, active: 0, you: true }],
      gear, host_layers: 0,
      crew: { available: ready, why: ready ? '' : phase || (crews.length ? 'getting ready' : 'no crew yet: press Contribute to start one'), model: crewModel(), preview: true,
              recovering: c.fleet && String(c.fleet.status).startsWith('a device dropped') ? c.fleet.status : '', loading },
      scout: { available: false, why: 'Scout runs on computers with a graphics chip, on the device itself', model: '', state: 'off', where: 'off', pool: null },
      me: { eligible: true, why: '', host: c.role === 'host' },   // everyone can ask the crew; contributors go first in line
      jobs: {}, since: { opened: 0, crew_jobs: 0, crew_words: crewsSeen.network_words || 0, scout_jobs: 0 },
      route: { min_words: 60, keywords: ['plan', 'strategy', 'analyze', 'analyse', 'compare', 'research', 'step by step', 'in depth', 'detailed', 'essay', 'report', 'write code', 'debug', 'proof', 'itinerary', 'business plan', 'outline'] },
      code,
    };
  }

  // -- the five requests ----------------------------------------------------------------
  async function handle(url, opts = {}) {
    const path = url.pathname, method = (opts.method || 'GET').toUpperCase();
    const body = () => { try { return JSON.parse(opts.body || '{}'); } catch (e) { return {}; } };
    if (path === '/friends/status') return json(status(url.searchParams.get('dev') || ''));
    if (path === '/scout/plan' && method === 'POST') {
      const text = String(body().text || '');
      const [want, why] = scoutRoute(text);
      const st = status('');
      if (want === 'crew' && st.crew.available) return json({ do: 'build', why });
      if (want === 'crew') return json({ do: 'scout', why, blocked: 'crew_down', blocked_why: st.crew.why });
      return json({ do: 'scout', why });
    }
    if (path === '/jobs' && method === 'POST') {
      const b = body(), j = newJob(b.mode || 'heavy');
      runJob(j, b);
      await sleep(10);
      // say who really answers: with no Scout here, quick questions go to the crew (11-27 audit)
      const note = b.mode === 'light' && scoutDown ? 'The crew answered this one (Scout isn’t available right now)' : '';
      return json({ id: j.id, model: j.model || crewModel(), status: j.status, note, queue_position: j.queue_position });
    }
    let m = path.match(/^\/jobs\/([a-z0-9]+)(\/(cancel|revise))?$/);
    if (m) {
      const j = JOBS.get(m[1]);
      if (!j) return json({ error: 'no such job' }, 404);
      if (m[3] === 'cancel') { j.cancelled = true; j.status = 'cancelled'; return json({ ok: true }); }
      if (m[3] === 'revise' && method === 'POST') {
        if (!j.deep) return json({ error: 'nothing to revise yet' }, 409);
        const n = newJob('heavy');
        runJob(n, { mode: 'heavy', split: true, messages: j.deep.messages, change: String(body().change || ''), effort: j.effort || 'short' });
        return json({ id: n.id, model: crewModel(), status: n.status, queue_position: 0 });
      }
      return json({ status: j.status, text: j.text, model: j.model || crewModel(), error: j.error, queue_position: j.queue_position, progress: j.progress, kit_pct: j.kit_pct == null ? null : j.kit_pct });
    }
    if (path === '/device/identify' || path === '/probe/report') {
      try { const r = await window.__ndcFetch(url.href, opts); if (r.ok) return r; } catch (e) {}
      return json({ label: deviceName(), confidence: 'reported', prior_mb: mobile ? 512 : 2048, how: 'from what the browser reports' });
    }
    if (path === '/scout/local/info') {
      try { const r = await window.__ndcFetch(url.href, opts); if (r.ok) return r; } catch (e) {}
      return json({ available: false, why: 'no Scout on the network right now' });
    }
    return window.__ndcFetch(url.href, opts);
  }
  // unfinished jobs from before a reload pick up where they left off, once the crew is reachable
  (async () => {
    let saved = [];
    try { saved = JSON.parse(ls.get(JOB_KEY) || '[]'); } catch (e) { saved = []; }
    const todo = [];
    for (const sj of saved) {
      if (!sj || !sj.id || JOBS.has(sj.id)) continue;
      const j = { ...sj, queue_position: 0, progress: '', cancelled: false };
      JOBS.set(j.id, j);
      if (j.status === 'queued' || j.status === 'processing') { j.status = 'processing'; j.progress = 'Picking up where it left off…'; todo.push(j); }
    }
    if (!todo.length) return;
    for (let i = 0; i < 240 && !(c.meet && c.meet.host); i++) await new Promise((ok) => setTimeout(ok, 500));
    for (const j of todo) runJob(j, { ...j.body, resume: true });
  })();
  return { handle, c, refreshCrews: pollCrews, jobs: JOBS };
}
