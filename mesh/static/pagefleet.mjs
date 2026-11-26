// The page host's device side (Decision #184, step 2): what mesh/fleet.py does for the
// Python host, in the page. Devices that link in are measured (the probe they already
// answer + 5 pings), planned with the same planner (mesh/static/planner.mjs), loaded with
// the same hello frame, and seated in order; a device that drops is unseated and the pool
// re-plans; an answer that loses a device mid-way waits for the new chain and starts over.
//
//   const fleet = new PageFleet({ model, edges, makeLocal, say })   // model: /host/model
//   fleet.add(link, name)          // a device's link (RemoteStage frames)
//   await fleet.generate(ids, n)   // -> { ids }

import { RemoteStage, PageCoordinator, localStage } from './pagehost.mjs';
import { planLatency, carriesLayers, minLayers, rangesFromPlan } from './planner.mjs';

export class PageFleet {
  constructor({ model, edges, makeLocal = null, hostMs = 5, hostMax = 0, budgets = null,
                settleMs = 1500, workers = 1, say = () => {}, log = () => {} }) {
    Object.assign(this, { model, edges, makeLocal, hostMs, hostMax, budgets, settleMs, workers, say, log });
    this.devices = new Map();          // name -> { stage, link, measured, alive, loaded }
    this.stages = [];
    this.coordinator = null;
    this.status = 'waiting for devices';
    this.planNo = 0;
    this.planning = Promise.resolve();
    this.readyWaiters = [];
    this.local = null;                 // the host's own last layers, if any
  }

  // -- devices -------------------------------------------------------------------
  async add(link, name) {
    const stage = new RemoteStage(link, name);
    const d = { name, link, stage, alive: true, measured: null, loaded: null };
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
      }, undefined, 120000);
      const pings = [];
      for (let i = 0; i < 5; i++) {
        const t = performance.now();
        await stage.call({ op: 'ping' }, undefined, 15000);
        pings.push(performance.now() - t);
      }
      d.measured = { ms_per_layer: +r.ms_per_layer, budget_mb: +(r.budget_mb ?? 400), kind: r.kind,
                     round_trip_ms: Math.round((Math.min(...pings) + 2) * 10) / 10 };
      this.log({ event: 'device_measured', name, ...d.measured });
    } catch (e) {
      this.log({ event: 'probe_failed', name, error: String(e.message || e) });
      d.measured = { ms_per_layer: 1e6, budget_mb: 0, kind: 'no-gpu', round_trip_ms: 1e6 };
    }
    if (d.alive) this._schedule();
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
    this.timer = setTimeout(() => { this.planning = this.planning.then(() => this.plan()).catch((e) => {
      this.status = `waiting: ${e.message}`; this.log({ event: 'plan_waiting', why: e.message });
    }); }, this.settleMs);
  }

  // -- planning --------------------------------------------------------------------
  async plan() {
    const M = this.model;
    const live = [...this.devices.values()].filter((d) => d.alive && d.measured);
    if (live.length < this.workers) { this.status = `waiting for devices (${live.length} of ${this.workers})`; return; }
    const devs = live.map((d) => ({ name: d.name, ms_per_layer: d.measured.ms_per_layer,
                                    max_layers: Math.floor(d.measured.budget_mb * 1e6 / M.layer_bytes),
                                    round_trip_ms: d.measured.round_trip_ms }));
    const why = carriesLayers(devs, M.layers);
    for (const d of devs) if (why[d.name]) d.max_layers = 0;
    const plan = planLatency(devs, M.layers, this.hostMs, this.hostMax, this.hostMax > 0 ? 0 : 0, minLayers(M.layers));
    const { names, ranges, hostStart } = rangesFromPlan(plan, devs.map((d) => d.name));
    const no = ++this.planNo;
    this.log({ event: 'plan', no, layers: plan.layers, host_layers: plan.host_layers, ms_per_token: plan.ms_per_token });
    this.status = 'loading layers';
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
    this.coordinator = new PageCoordinator(this.edges, stages);
    this.status = 'ready';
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
      try {
        return await co.generateIds(ids, maxTokens, opts);
      } catch (e) {
        if (attempt >= 2) throw e;
        this.log({ event: 'answer_restarted', why: String(e.message || e) });
        if (this.coordinator === co) { this.coordinator = null; this._schedule(); }
      }
    }
  }
}
