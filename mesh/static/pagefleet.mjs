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
import { planLatency, carriesLayers, minLayers, rangesFromPlan } from './planner.mjs';

// Upgrades (Butch 11-26: "we dont want the crew to keep re-planning and never launching but
// we do want to account for fast devices when they come online"): a device that joins a
// working pool is used only when the pool would be clearly faster with it, it has stayed
// online a while, and the last upgrade wasn't recent. The new device downloads its slice
// while the current chain keeps answering; the swap happens between answers.
export const UPGRADE = { gain: 0.15, holdMs: 120000, everyMs: 600000, freeCost: 0.25 };
export const STEP_UP_MAX_MB = 6144;   // keep in step with mesh/webbk.py and mesh/fleet.py

export class PageFleet {
  constructor({ model, edges, makeLocal = null, hostMs = 5, hostMax = 0, budgets = null,
                settleMs = 1500, workers = 1, say = () => {}, log = () => {}, upgrade = UPGRADE,
                measureOverride = null, spikeMaxMb = null, reserveGraceMs = 20000, chain = true }) {
    Object.assign(this, { model, edges, makeLocal, hostMs, hostMax, budgets, settleMs, workers, say, log,
                          upgrade: { ...UPGRADE, ...upgrade }, measureOverride, spikeMaxMb, reserveGraceMs, chain });
    this.chainOffUntil = 0;            // a chain that failed: the star way for a while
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

  close() { clearInterval(this.beat); clearTimeout(this.timer); }

  // -- devices -------------------------------------------------------------------
  // reserve (11-27, Butch: "ideally with more devices a device could solely be host and not
  // need to feed layers"): the hosting page's own device. It is measured like any other but
  // carries layers only when the other devices can't hold the model; once they can, the
  // crew moves off it, so the host is left to coordinate.
  async add(link, name, { reserve = false } = {}) {
    const stage = new RemoteStage(link, name, (h) => this._relaySignal(name, h));
    const d = { name, link, stage, alive: true, measured: null, loaded: null, reserve };
    const old = this.devices.get(name);
    if (old) this._lost(name, 'reconnected');
    this.devices.set(name, d);
    link.addEventListener('close', () => this._lost(name, 'link closed'));
    const M = this.model;
    try {
      const layerMb = Math.floor(M.layer_bytes / 1e6) + 1;
      const { header: r } = await stage.call({
        op: 'probe', hidden: M.hidden, heads: M.heads, kv_heads: M.kv_heads, head_dim: M.head_dim,
        intermediate: M.intermediate, bits: M.bits, budgets: this.budgets,
        need_mb: Math.ceil(minLayers(M.layers) * M.layer_bytes / 1e6 / 0.8), layer_mb: layerMb,
        spike_max_mb: this.spikeMaxMb,
      }, undefined, 120000);
      const pings = [];
      for (let i = 0; i < 5; i++) {
        const t = performance.now();
        await stage.call({ op: 'ping' }, undefined, 15000);
        pings.push(performance.now() - t);
      }
      d.measured = { ms_per_layer: +r.ms_per_layer, budget_mb: +(r.budget_mb ?? 400), kind: r.kind,
                     round_trip_ms: Math.round((Math.min(...pings) + 2) * 10) / 10, mem: r.mem || null };
      d.probeArgs = { op: 'probe', hidden: M.hidden, heads: M.heads, kv_heads: M.kv_heads, head_dim: M.head_dim,
        intermediate: M.intermediate, bits: M.bits, budgets: this.budgets, layer_mb: layerMb,
        need_mb: Math.ceil(minLayers(M.layers) * M.layer_bytes / 1e6 / 0.8), spike_max_mb: this.spikeMaxMb };
      if (this.measureOverride) Object.assign(d.measured, this.measureOverride(name, d.measured) || {});
      d.since = Date.now();
      this.log({ event: 'device_measured', name, ...d.measured });
    } catch (e) {
      this.log({ event: 'probe_failed', name, error: String(e.message || e) });
      d.measured = { ms_per_layer: 1e6, budget_mb: 0, kind: 'no-gpu', round_trip_ms: 1e6 };
    }
    if (!d.alive) return;
    if (this.coordinator) this._watchUpgrade(d);    // a working pool: only a clear win changes it
    else this._schedule();
  }

  // chain mode: devices open WebRTC links to each other; the host passes the two short
  // connection messages along (like the Python host), only between devices in the chain
  _relaySignal(from, h) {
    if (!['offer', 'answer'].includes(h.kind) || h.purpose !== 'relay' && h.kind === 'offer') return;
    const src = this.devices.get(from), dst = this.devices.get(h.to);
    if (!src || !dst || src === dst || !dst.alive) return;
    const sdp = String(h.sdp || '');
    if (sdp.length > 20000) return;
    try { dst.link.send(encodeFrame({ op: 'rtc', kind: h.kind, sid: String(h.sid || '').slice(0, 40), sdp, from, ...(h.purpose === 'relay' ? { purpose: 'relay' } : {}) })); } catch (e) {}
  }

  // the plan: without reserve devices when the others hold the model, else with them
  _planFor(live) {
    const M = this.model;
    const build = (list) => {
      const devs = list.map((d) => ({ name: d.name, ms_per_layer: d.measured.ms_per_layer,
                                      max_layers: Math.floor(d.measured.budget_mb * 1e6 / M.layer_bytes),
                                      round_trip_ms: d.measured.round_trip_ms }));
      const why = carriesLayers(devs, M.layers);
      for (const d of devs) if (why[d.name]) d.max_layers = 0;
      return { devs, plan: planLatency(devs, M.layers, this.hostMs, this.hostMax, 0, minLayers(M.layers)) };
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
    const g = 1 - cand.plan.ms_per_token / this.current.msPerToken;
    const frees = cand.freesReserve && this.usesReserve() && g > -this.upgrade.freeCost;
    if (g < this.upgrade.gain && !frees) return;   // still a clear win (or frees the host)?
    const M = this.model;
    const { names, ranges } = rangesFromPlan(cand.plan, cand.devs.map((d) => d.name));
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
    // 2. between answers: hold new ones, let the running ones finish, then swap
    const old = this.coordinator;
    this.coordinator = null;
    this.status = 'switching to a faster chain';
    while (this.inFlight > 0) await new Promise((r) => setTimeout(r, 100));
    this.lastUpgrade = Date.now();
    try {
      await this._apply(cand.plan, names, ranges);
      this.log({ event: 'upgraded', ms_per_token: cand.plan.ms_per_token });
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
    for (const w of d.stage.waits.values()) w.reject(new Error(`${name}: ${why}`));
    d.stage.waits.clear();
    this.devices.delete(name);
    this.log({ event: 'worker_lost', name, why });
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
  async _stepUp() {
    let raised = false;
    this.stepped = this.stepped || new Map();
    for (const d of this.devices.values()) {
      const m = d.measured, mem = m && m.mem;
      if (!d.alive || !m || m.kind !== 'desktop' || !mem || mem.stop !== 'ceiling' || !mem.tested_mb
          || mem.tested_mb >= STEP_UP_MAX_MB || d.loaded || Date.now() - (this.stepped.get(d.name) || 0) < 3600e3) continue;
      this.stepped.set(d.name, Date.now());
      try {
        const want = Math.min(STEP_UP_MAX_MB, Math.floor(mem.tested_mb * 1.6));
        const { header: r } = await d.stage.call({ ...d.probeArgs, ceiling_mb: want }, undefined, 120000);
        this.log({ event: 'device_stepped_up', name: d.name, was_mb: m.budget_mb, now_mb: r.budget_mb });
        if (+r.budget_mb > m.budget_mb) { d.measured = { ...m, budget_mb: +r.budget_mb, mem: r.mem || mem }; raised = true; }
      } catch (e) { this.log({ event: 'step_up_failed', name: d.name, error: String(e.message || e) }); }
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
    const { names, ranges, hostStart } = rangesFromPlan(plan, devs.map((d) => d.name));
    this.log({ event: 'plan', layers: plan.layers, host_layers: plan.host_layers, ms_per_token: plan.ms_per_token });
    this.status = 'loading layers';
    await this._apply(plan, names, ranges);
  }

  async _apply(plan, names, ranges) {
    const M = this.model;
    const hostStart = ranges.length ? ranges[ranges.length - 1][1] : 0;
    const no = ++this.planNo;
    const stages = [];
    for (const [i, name] of names.entries()) {
      const d = this.devices.get(name);
      if (!d || !d.alive) throw new Error(`${name} left while planning`);
      const [a, b] = ranges[i];
      if (!d.loaded || d.loaded[0] !== a || d.loaded[1] !== b) {
        await d.stage.load(M.model_id, a, b);
        d.loaded = [a, b];
        this.log({ event: 'worker_hello', name, layers: [a, b] });
      }
      stages.push(d.stage);
    }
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
    const run = useChain ? [new ChainStage(remote), ...stages.filter((st) => !(st instanceof RemoteStage))] : stages;
    this.current = { msPerToken: plan.ms_per_token, layers: plan.layers };
    this.coordinator = new PageCoordinator(this.edges, run);
    if (useChain) this.log({ event: 'chain_on', devices: remote.map((st) => st.name) });
    this.status = 'ready';
    this.everReady = true;
    this.log({ event: 'chat_ready', stages: names.map((n, i) => [n, ranges[i]]), host: hostStart < M.layers ? [hostStart, M.layers] : null });
    for (const w of this.readyWaiters.splice(0)) w();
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
    for (let attempt = 0; ; attempt++) {
      await this.ready();
      const co = this.coordinator;
      this.inFlight += 1;
      // contribution credit (11-27): the host counts the words each device really helped
      // write (it ran the chain, so a device can't claim work it didn't do)
      const crew = this._crewNow();
      let n = 0;
      const onToken = opts.onToken;
      try {
        return await co.generateIds(ids, maxTokens, { ...opts, onToken: (t) => { n++; if (onToken) onToken(t); } });
      } catch (e) {
        this._chainFailed(co, e);
        if (attempt >= 2) throw e;
        this.log({ event: 'answer_restarted', why: String(e.message || e) });
        if (opts.onRestart) opts.onRestart();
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
    if (co !== this.coordinator) throw Object.assign(new Error('the crew changed: starting over'), { restart: true });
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
    this.chainOffUntil = Date.now() + 600000;
    this.log({ event: 'chain_off', why: String(e && e.message || e), minutes: 10 });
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
