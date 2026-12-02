// The page host's device side (Decision #184, step 2): what mesh/fleet.py does for the
// Python host, in the page. Devices that link in are measured (the probe they already
// answer + 5 pings), planned with the same planner (mesh/static/planner.mjs), loaded with
// the same hello frame, and seated in order; a device that drops is unseated and the pool
// re-plans; an answer that loses a device mid-way waits for the new chain and starts over.
//
//   const fleet = new PageFleet({ model, edges, makeLocal, say })   // model: /host/model
//   fleet.add(link, name)          // a device's link (RemoteStage frames)
//   await fleet.generate(ids, n)   // -> { ids }

import { RemoteStage, PageCoordinator, ChainStage, localStage, encodeFrame } from './pagehost.mjs';
import { planLatency, carriesLayers, minLayers, rangesFromPlan, stickyOrder } from './planner.mjs';

// Upgrades (Butch 11-26: "we dont want the crew to keep re-planning and never launching but
// we do want to account for fast devices when they come online"): a device that joins a
// working pool is used only when the pool would be clearly faster with it, it has stayed
// online a while, and the last upgrade wasn't recent. The new device downloads its slice
// while the current chain keeps answering; the swap happens between answers.
export const UPGRADE = { gain: 0.15, holdMs: 120000, everyMs: 600000, freeCost: 0.25 };
export const STEP_UP_MAX_MB = 49152;  // 11-27: a backstop; the climb stops where the GPU says out of memory (keep in step with mesh/webbk.py)

// Math checks (11-27, docs/PARITY.md; the Python host's mesh/mathcheck.py rules): while the crew
// is idle, realistic rows go through each device's slice in a session that looks like any
// other, and a different device (the host's own first: the host is trusted) computes the same
// layers one at a time and compares. Near the line: a strike and a recheck with other rows;
// far off, or three near misses: banned for a day, by every host (the meeting point keeps it).
export const CHECK = { firstMs: 30000, everyMs: 900000, cos: 0.99, rel: 0.15, nearCos: 0.95, nearRel: 0.35,
                       strikes: 3, recheckMs: 60000, banMs: 864e5, rows: 4, timeoutMs: 900000, maxMb: 1500 };
// 11-27: the model's hidden numbers have a few giants (the same few positions, every row);
// cosine over everything is decided by them, so a device scrambling a third of the rest still
// scored 0.999. The bulk (everything but the top 1% by size) is compared on its own too, and
// the worse of the two decides.
export function verdict(got, want) {
  const m = (idx) => {
    let dot = 0, ng = 0, nw = 0, nd = 0;
    for (const i of idx) { const a = got[i], b = want[i]; dot += a * b; ng += a * a; nw += b * b; nd += (a - b) ** 2; }
    return [dot / ((Math.sqrt(ng) || 1) * (Math.sqrt(nw) || 1)), Math.sqrt(nd) / (Math.sqrt(nw) || 1)];
  };
  const all = [...Array(want.length).keys()];
  const cut = [...want].map(Math.abs).sort((a, b) => a - b)[Math.floor(want.length * 0.99)];
  const bulk = all.filter((i) => Math.abs(want[i]) <= cut);
  const [c1, r1] = m(all), [c2, r2] = m(bulk);
  const cos = Math.min(c1, c2), rel = Math.max(r1, r2);
  const fin = (x) => (Number.isFinite(x) ? +x.toFixed(5) : null);
  return { cos: fin(cos), rel: fin(rel), cos_all: fin(c1), cos_bulk: fin(c2) };
}

const TESTS_KEY = 'ndc_tests', TEST_TTL_MS = 12 * 3600e3;
function rememberedTest(dev) {
  try { const t = JSON.parse(globalThis.localStorage.getItem(TESTS_KEY) || '{}')[dev]; return t && Date.now() - t.at < TEST_TTL_MS ? t : null; } catch (e) { return null; }
}
function rememberTest(dev, testedMb, kind = '') {
  try {
    const all = JSON.parse(globalThis.localStorage.getItem(TESTS_KEY) || '{}');
    for (const [k, v] of Object.entries(all)) if (Date.now() - v.at > TEST_TTL_MS) delete all[k];
    const old = all[dev];
    all[dev] = { tested_mb: old && Date.now() - old.at < TEST_TTL_MS ? Math.max(old.tested_mb, testedMb) : testedMb, at: Date.now(), kind: kind || (old && old.kind) || '' };
    globalThis.localStorage.setItem(TESTS_KEY, JSON.stringify(all));
  } catch (e) {}
}

// 12-01: the memory a computer set aside to run Scout itself (it says so in its probe), and how
// much of it the crew may borrow without going past what the memory test held
function scoutRoom(r) { return r && !r.lend_share && r.scout_local && r.scout_local.ok ? Math.max(0, +r.scout_local.need_mb || 0) : 0; }
function lendable(m) {
  if (!m || !m.scout_mb || !m.mem || !m.mem.tested_mb) return 0;
  return Math.max(0, Math.min(m.scout_mb, m.mem.tested_mb - m.budget_mb - m.scout_mb));
}

export class PageFleet {
  constructor({ model, edges, makeLocal = null, hostMs = 5, hostMax = 0, budgets = null,
                settleMs = 1500, workers = 1, say = () => {}, log = () => {}, upgrade = UPGRADE,
                measureOverride = null, spikeMaxMb = null, reserveGraceMs = 20000, chain = true, check = {}, onBan = null, probationMs = 600000 }) {
    Object.assign(this, { model, edges, makeLocal, hostMs, hostMax, budgets, settleMs, workers, say, log,
                          upgrade: { ...UPGRADE, ...upgrade }, measureOverride, spikeMaxMb, reserveGraceMs, chain });
    this.chainOffUntil = 0;            // a chain that failed: the star way for a while
    this.check = { ...CHECK, ...check };
    this.probationMs = probationMs;
    this.onBan = onBan;                // tell the meeting point (every later host refuses the device too)
    this.banned = new Map();           // dev -> until (ms)
    this.strikes = new Map();          // dev -> near misses in a row
    this.inFlight = 0;
    this.lastUpgrade = 0;
    this.current = null;               // { msPerToken, layers }
    this.upgrading = false;
    this.devices = new Map();          // name -> { stage, link, measured, alive, loaded }
    this.stages = [];
    this.coordinator = null;
    this.status = 'waiting for devices';
    this.planNo = 0;
    this.planning = Promise.resolve();
    this.readyWaiters = [];
    this.local = null;                 // the host's own last layers, if any
    this.born = Date.now();
    this.work = new Map();             // name -> {words, layer_words} since the last takeWork()
    this.served = 0;                   // words answered since the last takeWork()
    // heartbeat: a device page hangs up after 45 s of silence (its way of noticing a dead
    // host), and a device that stops answering is gone (like mesh/fleet.py's heartbeat)
    this.beat = setInterval(() => {
      for (const d of this.devices.values()) {
        if (!d.alive || d.busyPing) continue;
        // a device working on something (a load, an answer) answers in order: it is alive
        // while its frames keep coming (loads send progress every few seconds)
        if (d.stage.waits.size > 0) {
          if (Date.now() - d.stage.lastHeard > 60000) { this._lost(d.name, 'silent for 60 s while busy'); continue; }
          // still send one: the page counts silence by frames ARRIVING (it would hang up
          // after 45 s), and answers this one after its current work (reply ignored)
          try { d.link.send(encodeFrame({ op: 'ping', id: 0 })); } catch (e) {}
          continue;
        }
        d.busyPing = true;
        d.stage.call({ op: 'ping' }, undefined, 20000)
          .catch((e) => this._lost(d.name, `heartbeat: ${e.message || e}`))
          .finally(() => { d.busyPing = false; });
      }
    }, 10000);
    if (this.beat.unref) this.beat.unref();
  }

  close() { this.closed = true; clearInterval(this.beat); clearTimeout(this.timer); clearTimeout(this.checkTimer); clearTimeout(this.chainRetry); }

  // -- devices -------------------------------------------------------------------
  // reserve (11-27, Butch: "ideally with more devices a device could solely be host and not
  // need to feed layers"): the hosting page's own device. It is measured like any other but
  // carries layers only when the other devices can't hold the model; once they can, the
  // crew moves off it, so the host is left to coordinate.
  async add(link, name, { reserve = false } = {}) {
    if (this.isBanned(name)) {
      this.log({ event: 'device_refused', name, why: 'failed a math check (banned for a day)' });
      try { link.close(); } catch (e) {}
      return;
    }
    const stage = new RemoteStage(link, name, (h, blob) => (h.op === 'rtc' ? this._relaySignal(name, h)
      : h.to_slot ? this._toSlot(name, h, blob) : h.to_asker ? this._toAsker(name, h, blob) : this.onAskerError && this.onAskerError(h)));
    const d = { name, link, stage, alive: true, measured: null, loaded: null, reserve };
    const old = this.devices.get(name);
    if (old) this._lost(name, 'reconnected');
    this.devices.set(name, d);
    link.addEventListener('close', () => this._lost(name, 'link closed'));
    const M = this.model;
    // 11-27 (the Python host's rule): a device tested in the last 12 h is not pushed past what
    // it already proved (the memory test is what kills phones)
    // (phones and tablets only: computers climb, and start from their own best, 11-27)
    const known = rememberedTest(name);
    const spikeMax = known && known.kind !== 'desktop' ? Math.min(this.spikeMaxMb || 16384, known.tested_mb) : this.spikeMaxMb;
    try {
      const layerMb = Math.floor(M.layer_bytes / 1e6) + 1;
      const { header: r } = await stage.call({
        op: 'probe', hidden: M.hidden, heads: M.heads, kv_heads: M.kv_heads, head_dim: M.head_dim,
        intermediate: M.intermediate, bits: M.bits, budgets: this.budgets,
        need_mb: Math.ceil(minLayers(M.layers) * M.layer_bytes / 1e6 / 0.8), layer_mb: layerMb,
        spike_max_mb: spikeMax,
      }, undefined, 120000);
      const pings = [];
      for (let i = 0; i < 5; i++) {
        const t = performance.now();
        await stage.call({ op: 'ping' }, undefined, 15000);
        pings.push(performance.now() - t);
      }
      d.storageMb = +r.storage_mb || 0;
      d.saved = Array.isArray(r.saved) ? r.saved.slice(0, 2000) : [];
      d.measured = { ms_per_layer: +r.ms_per_layer, budget_mb: +(r.budget_mb ?? 400), kind: r.kind,
                     round_trip_ms: Math.round((Math.min(...pings) + 2) * 10) / 10, mem: r.mem || null, scout_mb: scoutRoom(r) };
      d.probeArgs = { op: 'probe', hidden: M.hidden, heads: M.heads, kv_heads: M.kv_heads, head_dim: M.head_dim,
        intermediate: M.intermediate, bits: M.bits, budgets: this.budgets, layer_mb: layerMb,
        need_mb: Math.ceil(minLayers(M.layers) * M.layer_bytes / 1e6 / 0.8), spike_max_mb: this.spikeMaxMb };
      if (this.measureOverride) Object.assign(d.measured, this.measureOverride(name, d.measured) || {});
      d.since = Date.now();
      if (r.mem && r.mem.tested_mb > 0) rememberTest(name, r.mem.tested_mb, r.kind);
      this.log({ event: 'device_measured', name, ...d.measured, ...(known ? { remembered_mb: known.tested_mb } : {}) });
    } catch (e) {
      this.log({ event: 'probe_failed', name, error: String(e.message || e) });
      d.measured = { ms_per_layer: 1e6, budget_mb: 0, kind: 'no-gpu', round_trip_ms: 1e6 };
    }
    if (!d.alive) return;
    if (d.measured && d.measured.kind === 'desktop' && d.measured.mem && d.measured.mem.stop === 'ceiling') {
      await this.climb(d).catch(() => {});
      if (!d.alive) return;
    }
    if (this.onProbation(d)) {
      this.log({ event: 'probation', name, minutes: Math.round(this.probationMs / 60000), note: 'dropped while carrying layers: steady first' });
      const t = setTimeout(() => { if (d.alive && this.coordinator) this._watchUpgrade(d); }, this.probationMs + 1000);
      if (t.unref) t.unref();
    }
    if (this.coordinator) { this._watchUpgrade(d); this._seedHelpers(); }   // a working pool: only a clear win changes it
    else this._schedule();
  }

  // 12-02: hops into or out of the host's own slot, and its reply to an asker, go by the host: two
  // devices behind one home router often can't link directly, but both already reach the host.
  // Only between chain members, and only next to the host's own slot.
  _chainOf(remote) {
    const ch = new ChainStage(remote); ch.byHost = this._byHost(remote.map((st) => st.name));
    // chains being checked count too (the check runs before the chain takes questions)
    this._chains = (this._chains || []).concat([ch]).slice(-4);
    return ch;
  }
  // the chain names a hop belongs to: the chain answering, or one just built and being checked
  _chainFor(from, to) {
    for (const ch of [...(this._chains || [])].reverse()) {
      const names = ch.stages.map((st) => st.name);
      if (names.includes(from) && (!to || (ch.byHost || []).includes(to))) return names;
    }
    return null;
  }
  _slotName(stages) { const st = stages.find((x) => { const d = this.devices.get(x.name); return d && d.reserve; }); return st ? st.name : null; }
  _byHost(names) {
    const slot = this._slotName(names.map((name) => ({ name }))); if (!slot) return null;
    const i = names.indexOf(slot);
    return [slot, ...(i + 1 < names.length ? [names[i + 1]] : [])];
  }
  _toSlot(from, h, blob) {
    const names = this._chainFor(from, h.to_slot);
    const d = this.devices.get(h.to_slot);
    if (!d || !d.alive || !names) { this.log({ event: 'chain_signal_dropped', from, to: h.to_slot, kind: 'hop', why: !d || !d.alive ? 'receiver gone' : 'not next to the host’s own slot' }); return; }
    const { to_slot, ...rest } = h;
    try { d.link.send(encodeFrame(rest, blob)); } catch (e) {}
  }
  _toAsker(from, h, blob) {
    const names = this._chainFor(from);
    if (!names || from !== this._slotName(names.map((name) => ({ name })))) return;
    const { to_asker, ...rest } = h;
    if (this.onAskerFrame) this.onAskerFrame(String(rest.id || ''), encodeFrame(rest, blob));
  }

  // chain mode: devices open WebRTC links to each other; the host passes the two short
  // connection messages along (like the Python host), only between devices in the chain
  _relaySignal(from, h) {
    if (!['offer', 'answer'].includes(h.kind)) return;
    const src = this.devices.get(from), dst = this.devices.get(h.to);
    // a device answering or calling an asker (words stay on the asker's device, no extra trip)
    if (src && !dst && /^a:/.test(h.to || '') && this.onAskerSignal) return this.onAskerSignal(h.to, { op: 'rtc', kind: h.kind, sid: String(h.sid || '').slice(0, 40), sdp: String(h.sdp || '').slice(0, 20000), from });
    // 12-02: a chain link's signal that is dropped here says why (live: links to the host's own slot always failed)
    const dropped = (why) => { if (h.purpose === 'relay') this.log({ event: 'chain_signal_dropped', from, to: h.to, kind: h.kind, why }); };
    if (!src || !dst || src === dst || !dst.alive) return dropped(!src ? 'unknown sender' : !dst ? 'unknown receiver' : src === dst ? 'to itself' : 'receiver gone');
    // a device carrying layers never hands pieces out (its link is busy with answers): the
    // only link to it is the chain; piece links go to helpers (11-27, like the Python host)
    if (h.kind === 'offer' && h.purpose !== 'relay' && this.stages.includes(dst.stage)) return;
    const sdp = String(h.sdp || '');
    if (sdp.length > 20000) return dropped('connection message too long (' + sdp.length + ')');
    try { dst.link.send(encodeFrame({ op: 'rtc', kind: h.kind, sid: String(h.sid || '').slice(0, 40), sdp, from, ...(h.purpose === 'relay' ? { purpose: 'relay' } : {}) })); } catch (e) {}
  }

  // the plan: without reserve devices when the others hold the model, else with them
  // probation (11-27, the Python host's rule): a device that dropped while carrying layers
  // carries again only after PROBATION_MS steady, unless the crew can't run without it.
  // Mass drops (several within seconds: the host's side, a deploy) don't count.
  onProbation(d) {
    if (this.suspect === d.name) return true;          // left out while hunting a chain cheater
    const t = this.dropped && this.dropped.get(d.name);
    return !!t && Date.now() - (d.since || 0) < this.probationMs;
  }

  _planFor(live) {
    const steady = live.filter((d) => !this.onProbation(d));
    if (steady.length < live.length && steady.length) {
      try { return this._planFor2(steady); } catch (e) { /* not enough without them: use them */ }
    }
    return this._planFor2(live);
  }

  _planFor2(live) {
    const M = this.model;
    const build0 = (list, borrow) => {
      const devs = list.map((d) => ({ name: d.name, ms_per_layer: d.measured.ms_per_layer,
                                      max_layers: Math.floor((d.measured.budget_mb + (borrow ? lendable(d.measured) : 0)) * 1e6 / M.layer_bytes),
                                      round_trip_ms: d.measured.round_trip_ms }));
      const why = carriesLayers(devs, M.layers);
      for (const d of devs) if (why[d.name]) d.max_layers = 0;
      return { devs, plan: planLatency(devs, M.layers, this.hostMs, this.hostMax, 0, minLayers(M.layers)) };
    };
    // 12-01 (live: the crew sat at "the model has 48 layers, the devices can hold 45"): computers
    // keep room for running Scout themselves; when the crew can't form without it, it borrows that
    // room, never past what the memory test held (layers + Scout <= tested)
    const build = (list) => {
      try { return build0(list, false); }
      catch (e) {
        if (!/not enough memory/.test(String(e && e.message))) throw e;
        const r = build0(list, true);
        if (!this.borrowLogged) { this.borrowLogged = true; this.log({ event: 'borrowed_scout_room', devices: list.filter((d) => lendable(d.measured) > 0).map((d) => d.name) }); }
        return r;
      }
    };
    const others = live.filter((d) => !d.reserve);
    if (others.length && others.length < live.length) {
      try { return { ...build(others), freesReserve: true }; } catch (e) {}
    }
    return build(live);
  }

  // -- upgrades ----------------------------------------------------------------------
  _candidate() {
    return this._planFor([...this.devices.values()].filter((d) => d.alive && d.measured));
  }

  usesReserve() {
    return this.stages.some((st) => [...this.devices.values()].some((d) => d.reserve && d.stage === st));
  }

  _watchUpgrade(d) {
    let cand;
    try { cand = this._candidate(); } catch (e) { return; }
    const now = this.current ? this.current.msPerToken : Infinity;
    if (this._rejected(cand.plan)) return;            // tried within the hour: measured slower
    let gain = 1 - cand.plan.ms_per_token / now;
    let uses = (cand.plan.layers[d.name] || 0) > 0;
    // freeing the host is worth a change on its own unless the new chain is much slower
    if (cand.freesReserve && this.usesReserve() && uses && gain > -this.upgrade.freeCost) gain = Math.max(gain, this.upgrade.gain);
    this.log({ event: 'upgrade_check', name: d.name, now_ms: now, with_ms: cand.plan.ms_per_token,
               gain: Math.round(gain * 100) / 100, uses });
    if (!uses || gain < this.upgrade.gain) return;      // not worth a change
    const wait = Math.max(d.since + this.upgrade.holdMs - Date.now(), this.lastUpgrade + this.upgrade.everyMs - Date.now(), 0);
    clearTimeout(d.upgradeTimer);
    d.upgradeTimer = setTimeout(() => { if (d.alive) this.planning = this.planning.then(() => this._upgrade()).catch((e) => {
      this.log({ event: 'upgrade_failed', why: String(e.message || e) }); this.upgrading = false;
    }); }, wait);
  }

  async _upgrade() {
    if (!this.coordinator || this.upgrading) return;
    let cand;
    try { cand = this._candidate(); } catch (e) { return; }
    if (this._rejected(cand.plan)) return;
    const g = 1 - cand.plan.ms_per_token / this.current.msPerToken;
    const frees = cand.freesReserve && this.usesReserve() && g > -this.upgrade.freeCost;
    if (g < this.upgrade.gain && !frees) return;   // still a clear win (or frees the host)?
    const before = this.current;                    // measured; switched back to if the new one is slower
    const M = this.model;
    const { names, ranges } = rangesFromPlan(cand.plan, stickyOrder(cand.plan, cand.devs.map((d) => d.name), this._held()));
    this.upgrading = true;
    this.log({ event: 'upgrade_start', from_ms: this.current.msPerToken, to_ms: cand.plan.ms_per_token, layers: cand.plan.layers });
    // 1. devices not serving now download their new slices while the old chain answers
    const serving = new Set(this.stages);
    for (const [i, name] of names.entries()) {
      const d = this.devices.get(name);
      if (!d || serving.has(d.stage)) continue;
      const [a, b] = ranges[i];
      if (!d.loaded || d.loaded[0] !== a || d.loaded[1] !== b) { await d.stage.load(M.model_id, a, b); d.loaded = [a, b]; }
    }
    // the running chain's measured speed (a chain from before timing existed is timed now)
    if (before && before.measuredMs == null && this.coordinator) before.measuredMs = await this._measure(this.coordinator);
    // 2. between answers: hold new ones, let the running ones finish, then swap
    const old = this.coordinator;
    this.coordinator = null;
    this.status = 'switching to a faster chain';
    while (this.inFlight > 0) await new Promise((r) => setTimeout(r, 100));
    this.lastUpgrade = Date.now();
    try {
      await this._apply(cand.plan, names, ranges);
      this.log({ event: 'upgraded', ms_per_token: cand.plan.ms_per_token, measured_ms: this.current && this.current.measuredMs, was_measured_ms: before && before.measuredMs });
      // 12-01: the new chain is kept only if it measured faster (10% allowed for noise); else the
      // old one comes back (its devices still hold their layers) and this plan isn't tried for an hour
      const was = before && before.measuredMs, now = this.current && this.current.measuredMs;
      if (was && now && now > was * (1 + (this.upgrade.revertMargin ?? 0.1)) && before.plan) {
        (this.rejectedPlans = this.rejectedPlans || new Map()).set(this._sig(cand.plan.layers), Date.now() + 3600e3);
        this.log({ event: 'upgrade_reverted', measured_ms: now, was_measured_ms: was, why: 'the new chain measured slower' });
        this.coordinator = null; this.status = 'switching back: the new chain measured slower';
        await this._apply(before.plan, before.names, before.ranges);
      }
    } catch (e) {
      this.coordinator = old;                           // keep answering on the old chain
      this.status = 'ready';
      for (const w of this.readyWaiters.splice(0)) w();
      throw e;
    } finally {
      this.upgrading = false;
    }
  }

  _lost(name, why) {
    const d = this.devices.get(name);
    if (!d || !d.alive) return;
    d.alive = false;
    for (const set of (this.seeds || new Map()).values()) set.delete(name);
    for (const w of d.stage.waits.values()) w.reject(new Error(`${name}: ${why}`));
    d.stage.waits.clear();
    this.devices.delete(name);
    this.log({ event: 'worker_lost', name, why });
    if (this.stages.includes(d.stage) && /link closed|did not answer/.test(why)) {
      this.dropped = this.dropped || new Map();
      const now = Date.now();
      this.recentDrops = (this.recentDrops || []).filter((x) => now - x.t < 5000).concat({ name, t: now });
      if (this.recentDrops.length >= 2) for (const x of this.recentDrops) this.dropped.delete(x.name);   // a mass drop
      else this.dropped.set(name, now);
    }
    if (this.stages.includes(d.stage)) {
      this.coordinator = null;
      this.status = `a device dropped (${name}); re-planning`;
    }
    this._schedule();
  }

  _schedule() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => { this.planning = this.planning.then(() => this.plan()).catch(async (e) => {
      this.status = `waiting: ${e.message}`; this.log({ event: 'plan_waiting', why: e.message });
      if (/not enough memory/.test(String(e.message)) && await this._stepUp()) this._schedule();   // 11-26
    }); }, this.settleMs);
  }

  // 11-26: short of memory -> graphics-chip devices whose memory test stopped at the
  // browser's guess (not a real limit) test higher, once an hour each (mesh/fleet.py _step_up)
  // 11-27 (Butch: "use capable devices fully"): a computer climbs to its real limit right after it
  // joins (double, test, repeat), before it gets layers, not only when the crew runs short
  async climb(d) {
    for (let i = 0; i < 6 && d.alive && !d.loaded; i++) {
      const was = d.measured && d.measured.budget_mb;
      const up = await this._stepUp([d]);
      if (!up || !d.measured || d.measured.budget_mb <= was) break;
    }
  }

  async _stepUp(only = null) {
    let raised = false;
    this.stepped = this.stepped || new Map();
    for (const d of only || this.devices.values()) {
      const m = d.measured, mem = m && m.mem;
      // 11-27: while the crew is short, keep doubling until the device stops at a real limit
      // (out of memory, not our ceiling); a step that didn't help ends it for an hour
      const last = this.stepped.get(d.name) || { at: 0, flat: false };
      if (!d.alive || !m || m.kind !== 'desktop' || !mem || mem.stop !== 'ceiling' || !mem.tested_mb
          || mem.tested_mb >= STEP_UP_MAX_MB || d.loaded || (last.flat && Date.now() - last.at < 3600e3)) continue;
      try {
        const want = Math.min(STEP_UP_MAX_MB, Math.floor(mem.tested_mb * 2));
        const { header: r } = await d.stage.call({ ...d.probeArgs, ceiling_mb: want }, undefined, 120000);
        this.log({ event: 'device_stepped_up', name: d.name, was_mb: m.budget_mb, now_mb: r.budget_mb, held_mb: r.mem && r.mem.tested_mb });
        const up = +r.budget_mb > m.budget_mb;
        this.stepped.set(d.name, { at: Date.now(), flat: !up });
        if (up) { d.measured = { ...m, budget_mb: +r.budget_mb, mem: r.mem || mem, scout_mb: scoutRoom(r) }; raised = true; if (r.mem && r.mem.tested_mb) rememberTest(d.name, r.mem.tested_mb); }
      } catch (e) { this.stepped.set(d.name, { at: Date.now(), flat: true }); this.log({ event: 'step_up_failed', name: d.name, error: String(e.message || e) }); }
    }
    return raised;
  }

  // -- planning --------------------------------------------------------------------
  async plan() {
    const M = this.model;
    const live = [...this.devices.values()].filter((d) => d.alive && d.measured);
    // the minimum is for the first start; a crew that already answered re-plans with whoever is left
    if (!this.everReady && live.length < this.workers) { this.status = `waiting for devices (${live.length} of ${this.workers})`; return; }
    // a host that just started: its own device is measured first; give the others a moment
    // to link in before planning on it alone
    const wait = this.reserveGraceMs - (Date.now() - this.born);
    if (live.every((d) => d.reserve) && wait > 0) { this.status = 'waiting for devices'; clearTimeout(this.timer); this.timer = setTimeout(() => this._schedule(), wait); return; }
    const { devs, plan } = this._planFor(live);
    const { names, ranges, hostStart } = rangesFromPlan(plan, stickyOrder(plan, devs.map((d) => d.name), this._held()));
    this.log({ event: 'plan', layers: plan.layers, host_layers: plan.host_layers, ms_per_token: plan.ms_per_token });
    this.status = 'loading layers';
    await this._apply(plan, names, ranges);
  }

  // which layers of this model each device holds: saved on it (reported when measured) or loaded now
  _held() {
    const M = this.model, out = new Map();
    for (const d of this.devices.values()) {
      const h = new Set();
      for (const k of d.saved || []) {
        const m = /^(.*):(\d+)-(\d+)$/.exec(k);
        if (m && (m[1] === M.model_id || m[1] === M.shard_model)) for (let L = +m[2]; L < +m[3]; L++) h.add(L);
      }
      if (d.loaded) for (let L = d.loaded[0]; L < d.loaded[1]; L++) h.add(L);
      out.set(d.name, h);
    }
    return out;
  }

  async _apply(plan, names, ranges) {
    const M = this.model;
    const hostStart = ranges.length ? ranges[ranges.length - 1][1] : 0;
    const no = ++this.planNo;
    // 11-28 (live: the Mac sat idle until the PC finished loading): every device loads its
    // layers at the same time; the chain is assembled in order once all are in
    const stages = await Promise.all(names.map(async (name, i) => {
      const d = this.devices.get(name);
      if (!d || !d.alive) throw new Error(`${name} left while planning`);
      const [a, b] = ranges[i];
      if (!d.loaded || d.loaded[0] !== a || d.loaded[1] !== b) {
        const hello = await d.stage.load(M.model_id, a, b, 2048, { seeds: this._seedsFor(a, b, name) });
        d.loaded = [a, b];
        this.log({ event: 'worker_hello', name, layers: [a, b], source: hello && hello.source });
      }
      return d.stage;
    }));
    if (hostStart < M.layers) {
      if (!this.makeLocal) throw new Error('the host has no engine for its own layers');
      if (!this.local || this.local.range[0] !== hostStart) {
        this.local = { range: [hostStart, M.layers], stage: localStage(await this.makeLocal(hostStart, M.layers)) };
      }
      stages.push(this.local.stage);
    }
    if (no !== this.planNo) return;                 // a newer plan took over
    this.stages = stages;
    // the devices in a row are one chain (device to device), unless two of them couldn't link lately
    const remote = stages.filter((st) => st instanceof RemoteStage);
    const useChain = this.chain && remote.length >= 1 && Date.now() >= this.chainOffUntil;
    const run = useChain ? [this._chainOf(remote), ...stages.filter((st) => !(st instanceof RemoteStage))] : stages;
    this.current = { msPerToken: plan.ms_per_token, layers: plan.layers, plan, names, ranges, measuredMs: null };
    const co = new PageCoordinator(this.edges, run);
    if (useChain) this.log({ event: 'chain_on', devices: remote.map((st) => st.name) });
    // 11-28: the crew answers one known question before it's ready, and never says ready while
    // its answer is wrong (11-29: two days of "ready" crews answering nothing, a prompt-format bug)
    if (this.health) {
      this.status = 'checking the crew’s answers';
      let said = '', ok = false;
      try { const r = await co.generateIds(this.health.ids, 6, {}); said = this.health.text(r.ids || []); ok = this.health.check(said); }
      catch (e) { said = 'error: ' + String(e && e.message || e).slice(0, 80); }
      if (no !== this.planNo) return;
      this.log({ event: ok ? 'health_ok' : 'health_failed', said: said.slice(0, 60), order: names, ranges, chain: useChain });
      if (ok && useChain && !this.chainOkAt) this.chainOkAt = Date.now();
      // devices that can't link to each other: check the same order again through the host
      // (11-28 live: the check gave up on "no chain link" instead of trying the host's route)
      if (!ok && useChain && /no chain link|link closed|did not answer/.test(said)) {
        this._chainOff(said.slice(0, 80));
        clearTimeout(this.timer); this.timer = setTimeout(() => this._schedule(), 0);
        return;
      }
      if (!ok) {
        // a crew that answers wrong takes no questions (no workaround: the log says what it said)
        this.coordinator = null;
        this.status = 'the crew can’t answer correctly right now (checked); waiting for a change';
        return;
      }
    }
    // 12-01 (Butch: "it shouldnt just be an estimate, it needs to be tested"): the chain is timed
    // on real words before it takes questions; upgrades compare these measured speeds
    const ms = await this._measure(co);
    if (no !== this.planNo) return;
    this.current.measuredMs = ms;
    if (ms) this.log({ event: 'speed_measured', ms_per_word: ms, estimate_ms: plan.ms_per_token, order: names, ranges });
    this.coordinator = co;
    this.status = 'ready';
    this.everReady = true;
    this.log({ event: 'chat_ready', stages: names.map((n, i) => [n, ranges[i]]), host: hostStart < M.layers ? [hostStart, M.layers] : null });
    for (const w of this.readyWaiters.splice(0)) w();
    this._scheduleChecks(this.check.firstMs);
    this._seedHelpers();
  }

  // ms per word on real words (16 of them after the first), or null when there's nothing to time with
  async _measure(co) {
    if (!this.health || !this.health.speedIds || this.measureWords === 0) return null;
    const n = this.measureWords || 16, times = [];
    try {
      this.status = 'timing the crew';
      await co.generateIds(this.health.speedIds, n + 1, { onToken: () => times.push(performance.now()) });
    } catch (e) { return null; }
    if (times.length < 4) return null;
    return Math.round(10 * (times[times.length - 1] - times[0]) / (times.length - 1)) / 10;
  }

  _sig(layers) { return Object.entries(layers || {}).filter(([, k]) => k > 0).sort().map(([n, k]) => n + ':' + k).join(','); }
  _rejected(plan) { const t = (this.rejectedPlans || new Map()).get(this._sig(plan.layers)); return !!t && Date.now() < t; }

  // -- helpers keep pieces for others (Decision #180/#181, 11-27 in the page host) ----------
  // Devices that carry no layers keep a few layer pieces in storage and hand them to devices
  // that load, over direct links, so loads don't all come from Hugging Face. They also check
  // the crew's math (the checker picks them before devices carrying layers).
  _seedsFor(a, b, except) {
    const out = {};
    for (let L = a; L < b; L++) {
      const names = [...((this.seeds && this.seeds.get(L)) || [])].filter((n) => n !== except);
      if (names.length) out[L] = names;
    }
    return out;
  }
  async _seedHelpers() {
    if (this.seeding || !this.coordinator) return;
    this.seeding = true;
    this.seeds = this.seeds || new Map();
    try {
      const M = this.model, layerMb = M.layer_bytes / 1e6;
      const helpers = [...this.devices.values()].filter((d) => d.alive && d.measured && !d.reserve && !this.stages.includes(d.stage)
        && !this.isBanned(d.name) && !d.seeded);
      for (const h of helpers) {
        // fewest-held layers first, as many as its storage takes (phones keep ~400 MB at most)
        const room = Math.floor(Math.min(h.storageMb || 0, 4000) * 0.8 / layerMb);
        if (room < 1) { h.seeded = true; continue; }
        const held = (L) => ((this.seeds.get(L) || new Set()).size);
        const want = [...Array(M.layers).keys()].sort((x, y) => held(x) - held(y) || x - y).slice(0, room);
        h.seeded = true;
        try {
          const { header: r } = await h.stage.call({ op: 'seed', layers: want, seeds: this._seedsFor(0, M.layers, h.name) }, undefined, 3600e3);
          for (const L of r.layers || []) { if (!this.seeds.has(L)) this.seeds.set(L, new Set()); this.seeds.get(L).add(h.name); }
          this.log({ event: 'seeded', name: h.name, layers: r.layers || [] });
        } catch (e) { h.seeded = false; this.log({ event: 'seed_failed', name: h.name, error: String(e && e.message || e) }); }
      }
    } finally { this.seeding = false; }
  }

  // -- math checks ---------------------------------------------------------------------
  isBanned(dev) { const u = this.banned.get(dev); return !!u && u > Date.now(); }
  setBans(bans) {
    for (const [dev, until] of Object.entries(bans || {})) {
      this.banned.set(dev, +until);
      const d = this.devices.get(dev);
      if (d && d.alive && this.isBanned(dev)) { try { d.link.close(); } catch (e) {} }
    }
  }
  _scheduleChecks(ms) {
    clearTimeout(this.checkTimer);
    if (!this.check.everyMs) return;
    this.checkTimer = setTimeout(() => {
      this.runChecks().catch((e) => this.log({ event: 'math_check_skipped', why: String(e && e.message || e) }))
        .finally(() => { if (this.coordinator) this._scheduleChecks(this.check.everyMs); });
    }, ms);
    if (this.checkTimer.unref) this.checkTimer.unref();
  }

  // rows like the real ones, through every device in order (each device's input is the
  // previous device's real output), then each slice recomputed by another device
  async runChecks(only = null) {
    if (!this.coordinator || this.checking) return [];
    if (this.inFlight > 0 && !only) { this._scheduleChecks(30000); return []; }
    this.checking = true;
    const results = [];
    try {
      const M = this.model, H = M.hidden, n = this.check.rows;
      const pool = this.lastIds && this.lastIds.length >= n ? this.lastIds : [785, 6722, 315, 9625, 374, 12095, 13, 576];
      const start = Math.floor(Math.random() * Math.max(1, pool.length - n));
      let x = new Float32Array(n * H);
      pool.slice(start, start + n).forEach((id, r) => x.set(this.edges.embed(id), r * H));
      const serving = [...this.devices.values()].filter((d) => d.alive && d.loaded && this.stages.includes(d.stage))
        .sort((a, b) => a.loaded[0] - b.loaded[0]);
      const session = `ph${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
      const cases = [];
      try {
        for (const d of serving) {
          const y = await d.stage.forward(session, 0, x, n);
          cases.push({ d, x, y });
          x = y;
        }
      } finally { for (const d of serving) { try { await d.stage.reset(session); } catch (e) {} } }
      for (const c of cases) {
        if (only && c.d.name !== only) continue;
        const r = await this._checkOne(c.d, c.x, c.y, n, H);
        if (r) results.push(r);
      }
      // every device passed on its own: now the same kind of rows down the REAL chain (frames
      // shaped exactly like an answer's), so a device that behaves on checks but cheats only
      // inside the chain is caught too
      if (!only && results.length && results.every((r) => r.ok)) {
        const r = await this._chainCheck(cases[0].x, n, H);
        if (r) results.push(r);
      }
    } finally { this.checking = false; }
    return results;
  }

  async _chainCheck(x0, n, H) {
    const chain = this.coordinator && this.coordinator.stages.find((st) => st instanceof ChainStage);
    if (!chain) return null;
    const members = chain.stages.map((st) => [...this.devices.values()].find((d) => d.stage === st)).filter(Boolean);
    if (!members.length) return null;
    const a = Math.min(...members.map((d) => d.loaded[0])), b = Math.max(...members.map((d) => d.loaded[1]));
    const checker = this._checkerFor({ name: '' }, a, b);
    if (!checker || members.includes(checker)) { this.log({ event: 'chain_check_skipped', why: 'no idle device can rebuild the chain cheaply' }); return null; }
    const session = `ph${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
    let y;
    try { y = await chain.forward(session, 0, x0, n); } finally { await chain.reset(session).catch(() => {}); }
    const { blob } = await checker.stage.call({ op: 'check', model: this.model.model_id, start: a, end: b, n, hidden: H, wire: 'f32' },
                                              new Uint8Array(x0.buffer, x0.byteOffset, x0.byteLength), this.check.timeoutMs);
    const v = verdict(y, new Float32Array(blob.slice().buffer));
    const ok = v.cos !== null && v.rel !== null && v.cos >= this.check.cos && v.rel <= this.check.rel;
    this.log({ event: 'chain_check', devices: members.map((d) => d.name), layers: [a, b], by: checker.name, ...v, ok });
    if (!ok) this._findChainCheater(members, x0, n, H);
    return { name: 'chain', by: checker.name, ...v, ok };
  }

  // the chain is wrong but each device alone was right: leave one device out at a time
  // (if the others can still hold the model) until the chain is right again
  async _findChainCheater(members, x0, n, H) {
    if (this.hunting) return;
    this.hunting = true;
    try {
      for (const d of members) {
        if (!d.alive || d.reserve) continue;
        this.suspect = d.name;
        this.coordinator = null; this._schedule();
        try { await this.ready(180000); } catch (e) { break; }
        if (this.stages.includes(d.stage)) continue;      // couldn't plan without it
        const r = await this._chainCheck(x0, n, H).catch(() => null);
        if (r && r.ok) {
          this.suspect = null;
          this._judge(d, { cos: 0, rel: 9 }, 'it cheated only inside the chain');
          return;
        }
      }
      this.log({ event: 'chain_check_unresolved', note: 'the chain disagrees but no single device explains it' });
    } finally { this.suspect = null; this.hunting = false; }
  }

  // 11-27 (live: the host's own device, carrying 23 layers, was picked to recompute another
  // device's 25 layers, ~8.8 GB from Hugging Face; a question waited behind it for minutes):
  // a checker is never a device carrying layers, and a check is skipped when rebuilding the
  // slice would download more than CHECK.maxMb that the checker doesn't already keep.
  _checkerFor(d, a = d.loaded && d.loaded[0], b = d.loaded && d.loaded[1]) {
    const idle = (o) => o !== d && o.alive && o.measured && o.measured.budget_mb > 0 && !this.isBanned(o.name) && !this.stages.includes(o.stage);
    const cheap = (o) => {
      const missing = [...Array(Math.max(0, b - a)).keys()].filter((i) => !((this.seeds && this.seeds.get(a + i)) || new Set()).has(o.name)).length;
      return missing * this.model.layer_bytes / 1e6 <= this.check.maxMb;
    };
    const all = [...this.devices.values()].filter(idle);
    return all.filter(cheap).find((o) => o.reserve) || all.find(cheap) || null;
  }

  async _recompute(checker, d, x, n, H) {
    const [a, b] = d.loaded;
    const { blob } = await checker.stage.call({ op: 'check', model: this.model.model_id, start: a, end: b, n, hidden: H, wire: 'f32' },
                                              new Uint8Array(x.buffer, x.byteOffset, x.byteLength), this.check.timeoutMs);
    return new Float32Array(blob.slice().buffer);
  }

  async _checkOne(d, x, y, n, H) {
    const checker = this._checkerFor(d);
    if (!checker) { this.log({ event: 'math_check_skipped', name: d.name, why: 'no idle device can rebuild this slice cheaply' }); return null; }
    let want = await this._recompute(checker, d, x, n, H);
    let v = verdict(y, want), by = checker.name;
    const pass = (q) => q.cos !== null && q.rel !== null && q.cos >= this.check.cos && q.rel <= this.check.rel;
    // two devices disagree and neither is the host's own: the host's own device settles it
    if (!pass(v) && !checker.reserve) {
      const host = [...this.devices.values()].find((o) => o.reserve && o.alive && o !== d);
      if (host) {
        const third = await this._recompute(host, d, x, n, H);
        if (pass(verdict(y, third))) {            // the device was right: the checker's math is off
          this._judge(checker, verdict(want, third), 'its checks disagreed with the host');
          v = verdict(y, third); by = host.name; want = third;
        } else { v = verdict(y, third); by = host.name; }
      }
    }
    this.log({ event: 'math_check', name: d.name, layers: d.loaded, by, ...v, ok: pass(v) });
    this._judge(d, v, 'its math did not match');
    return { name: d.name, by, ...v, ok: pass(v) };
  }

  _judge(d, v, why) {
    const C = this.check;
    if (v.cos !== null && v.rel !== null && v.cos >= C.cos && v.rel <= C.rel) { this.strikes.delete(d.name); return; }
    const near = v.cos !== null && v.rel !== null && v.cos >= C.nearCos && v.rel <= C.nearRel;
    const k = (this.strikes.get(d.name) || 0) + 1;
    this.strikes.set(d.name, k);
    if (near && k < C.strikes) {
      this.log({ event: 'math_check_near', name: d.name, strikes: k, note: 'close to the line: checking again with other rows' });
      setTimeout(() => this.runChecks(d.name).catch(() => {}), C.recheckMs);
      return;
    }
    if (d.reserve) { this.log({ event: 'math_check_host_wrong', name: d.name, ...v }); return; }   // never ban the host's own device
    this.banned.set(d.name, Date.now() + C.banMs);
    this.strikes.delete(d.name);
    this.log({ event: 'device_failed_math', name: d.name, ...v, note: `${why}: banned for a day` });
    if (this.onBan) { try { this.onBan(d.name, C.banMs); } catch (e) {} }
    try { d.link.close(); } catch (e) {}
  }

  ready(timeoutMs = 600000) {
    if (this.coordinator) return Promise.resolve();
    return new Promise((ok, bad) => {
      const t = setTimeout(() => bad(new Error(`not ready: ${this.status}`)), timeoutMs);
      this.readyWaiters.push(() => { clearTimeout(t); ok(); });
    });
  }

  // an answer; if a device drops mid-way, wait for the new chain and start it over (once)
  async generate(ids, maxTokens, opts = {}) {
    // 11-29: a chain that fails mid-answer doesn't start the answer over: the next chain reads
    // the question plus the words written so far and carries on (same words: greedy decoding)
    const done = [];
    for (let attempt = 0; ; attempt++) {
      await this.ready();
      const co = this.coordinator;
      this.inFlight += 1;
      // contribution credit (11-27): the host counts the words each device really helped
      // write (it ran the chain, so a device can't claim work it didn't do)
      const crew = this._crewNow();
      const prompt = done.length ? ids.concat(done) : ids;
      this.lastIds = prompt.slice(-32);               // math checks use rows like real ones
      let n = 0;
      const onToken = opts.onToken;
      try {
        const r = await co.generateIds(prompt, maxTokens - done.length, { ...opts, onToken: (t) => { n++; done.push(t); if (onToken) onToken(t); } });
        return { ...r, ids: done.slice() };
      } catch (e) {
        this._chainFailed(co, e);
        if (attempt >= 2) throw e;
        this.log({ event: 'answer_continued', why: String(e.message || e), words_kept: done.length });
        if (!done.length && opts.onRestart) opts.onRestart();
        if (this.coordinator === co) { this.coordinator = null; this._schedule(); }
      } finally {
        this.inFlight -= 1;
        this._credit(crew, n);
      }
    }
  }

  // -- words stay on the asker's device (11-27, docs/PRIVACY.md) ------------------------
  // The asker turns its words into numbers and back itself; the crew only runs the middle.
  // A session is pinned to the chain it started on: if the chain changes (a device dropped,
  // an upgrade), its memory of the conversation is gone, so the asker starts over.
  async forwardHidden(sess, pos, X, n) {
    await this.ready();
    if (!sess.co) { sess.co = this.coordinator; sess.crew = this._crewNow(); }
    const co = sess.co;
    // 12-02: links turned back on mid-answer leave the same layers on the same devices, so an answer
    // already going the host's way finishes there (co.sameAs) instead of starting over
    if (co !== this.coordinator && co.sameAs !== this.coordinator) throw Object.assign(new Error('the crew changed: starting over'), { restart: true });
    try {
      const out = await co.run(sess.id, pos, X, n);
      this._credit(sess.crew, 1);                   // one word comes out of every step
      return out;
    } catch (e) {
      this._chainFailed(co, e);
      if (this.coordinator === co) { this.coordinator = null; this._schedule(); }
      throw Object.assign(e, { restart: true });
    }
  }

  _chainFailed(co, e) {
    // only when two devices couldn't link to each other (a home router in the way); a device
    // that dropped is just a drop: re-plan, keep the chain
    if (!co || !Array.isArray(co.stages) || !co.stages.some((st) => st instanceof ChainStage) || !/no chain link/.test(String(e && e.message || e))) return;
    this._chainOff(String(e && e.message || e));
  }

  // 12-01 (live: an iPad's whole Deep Brief went through the host: "two devices could not link"
  // while the crew formed, and nothing turned device-to-device links back on until the crew
  // changed): off for 2 minutes, then try again (when no answer is running); each failure in a
  // row doubles the wait, up to 10 minutes; links that then stay up 10 minutes reset it
  _chainOff(why) {
    if (this.chainOkAt && Date.now() - this.chainOkAt > 600000) this.chainOffMs = 0;
    this.chainOffMs = Math.min(600000, this.chainOffMs ? this.chainOffMs * 2 : (this.chainRetryMs || 120000));
    this.chainOffUntil = Date.now() + this.chainOffMs;
    this.chainOkAt = 0;
    this.log({ event: 'chain_off', why, minutes: +(this.chainOffMs / 60000).toFixed(1) });
    clearTimeout(this.chainRetry);
    const retry = () => {
      if (!this.chain || this.closed) return;
      // 12-02 (live: a Deep Brief keeps answers running the whole time, so links switched off as
      // it started stayed off to the end): with answers running, the links are checked beside them
      if (this.inFlight > 0) { this._relinkLive().then((r) => { if (r === 'later' && !this.closed) this.chainRetry = setTimeout(retry, 15000); }); return; }
      this.log({ event: 'chain_retry' });
      // the same plan again (same layers on the same devices: nothing reloads), only the links
      // are rebuilt; a crew that changed meanwhile plans afresh
      const cur = this.current;
      if (cur && cur.names.every((n) => { const d = this.devices.get(n); return d && d.alive; })) {
        this.planning = this.planning.then(() => this._apply(cur.plan, cur.names, cur.ranges)).catch(() => this._schedule());
      } else this._schedule();
    };
    this.chainRetry = setTimeout(retry, this.chainOffMs + 500);
  }

  // 12-02: device-to-device links back on while answers run: the same stages as a chain, checked on
  // the known question first; new answers take it, answers already running finish the host's way
  async _relinkLive() {
    // 'later': the crew is mid-change (no working setup to check beside); the retry comes back
    const co0 = this.coordinator;
    if (!this.chain || Date.now() >= this.chainOffUntil && co0 && co0.stages.some((st) => st instanceof ChainStage)) return 'done';
    if (!co0 || co0.stages.some((st) => st instanceof ChainStage)) return 'later';
    const remote = co0.stages.filter((st) => st instanceof RemoteStage);
    if (!remote.length) return 'done';
    this.log({ event: 'chain_retry', live: true, running: this.inFlight });
    const co = new PageCoordinator(this.edges, [this._chainOf(remote), ...co0.stages.filter((st) => !(st instanceof RemoteStage))]);
    let said = '', ok = !this.health;
    if (this.health) {
      try { const r = await co.generateIds(this.health.ids, 6, {}); said = this.health.text(r.ids || []); ok = this.health.check(said); }
      catch (e) { said = 'error: ' + String(e && e.message || e).slice(0, 80); }
    }
    if (this.closed) return 'done';
    if (this.coordinator !== co0) return 'later';                 // the crew changed meanwhile: check again on the new one
    if (!ok) { this._chainOff('live relink: ' + said.slice(0, 70)); return 'done'; }
    co0.sameAs = co;
    this.coordinator = co;
    this.chainOffUntil = 0; this.chainOkAt = Date.now();
    this.log({ event: 'chain_on', devices: remote.map((st) => st.name), live: true });
    return 'done';
  }

  // the chain an asker can talk to directly: only when every layer between the edges is on
  // devices (the host carries none); else the asker's numbers go through the host as before
  // 12-01 (live: an iPad's answers went through the host for a whole Deep Brief and the log
  // couldn't say why): the reason the direct path is off, sent to the asker
  directWhyNot() {
    const co = this.coordinator;
    if (!co) return 'the crew is not ready';
    if (Date.now() < this.chainOffUntil) return 'device-to-device links are off for a while (two devices could not link)';
    if (!co.stages.some((st) => st instanceof ChainStage)) return this.chain ? 'only one device carries layers' : 'chains are turned off';
    if (co.stages.length !== 1) return 'the host carries some layers itself';
    const slot = this._slotName(co.stages[0].stages || []);
    if (slot && co.stages[0].stages[0].name === slot) return 'the host’s own device carries the first layers (its steps go the host’s way)';
    return '';
  }

  directChain(sess) {
    const co = this.coordinator;
    if (!co || co.stages.length !== 1 || !(co.stages[0] instanceof ChainStage)) return null;
    sess.co = co; sess.crew = this._crewNow();
    const names = co.stages[0].stages.map((st) => st.name);
    // 12-02: the asker's own link goes to the first device; when that's the host's own slot the
    // asker's steps go the host's way (the host is that device), else the slot's hops go by the host
    const slot = this._slotName(co.stages[0].stages);
    if (slot && names[0] === slot) return null;
    const by = this._byHost(names);
    return { first: names[0], route: names.slice(1), last: names[names.length - 1], hidden: this.model.hidden,
             ...(by ? { by_host: by } : {}), ...(slot && names[names.length - 1] === slot ? { reply_by_host: true } : {}) };
  }
  relayFromAsker(asker, m, sess) {
    const chain = sess && sess.co && sess.co.stages[0] instanceof ChainStage ? sess.co.stages[0].stages.map((st) => st.name) : [];
    const d = this.devices.get(m.to);
    if (!d || !d.alive || !chain.includes(m.to) || !['offer', 'answer'].includes(m.kind)) return;
    try { d.link.send(encodeFrame({ op: 'rtc', kind: m.kind, sid: String(m.sid || '').slice(0, 40), sdp: String(m.sdp || '').slice(0, 20000), from: asker, purpose: 'relay' })); } catch (e) {}
  }

  async endHidden(sess) {
    const co = sess.co;
    if (co) for (const st of co.stages) { try { await st.reset(sess.id); } catch (e) {} }
  }

  // who carries the chain right now, and how many layers each: '@host' = the host's own layers
  _crewNow() {
    const out = [];
    for (const d of this.devices.values()) if (d.alive && d.loaded && this.stages.includes(d.stage)) out.push([d.name, d.loaded[1] - d.loaded[0]]);
    if (this.local && this.stages.includes(this.local.stage)) out.push(['@host', this.local.range[1] - this.local.range[0]]);
    return out;
  }

  _credit(crew, n) {
    if (!n) return;
    this.served += n;
    for (const [name, layers] of crew) {
      const w = this.work.get(name) || { words: 0, layer_words: 0 };
      w.words += n; w.layer_words += n * layers;
      this.work.set(name, w);
    }
  }

  // the work counted since the last call (the host sends it on to the directory)
  takeWork() {
    const out = { work: Object.fromEntries(this.work), served: this.served };
    this.work = new Map(); this.served = 0;
    return out;
  }
}
