// The Contribute button (Decision #184; Butch 11-26: "has to be plug and play for anyone by
// just going to site and hitting contribute"). One object puts the pieces together:
//
//   meeting point (MeetClient)  ->  who hosts right now (the lease)
//   this page hosts             ->  PageFleet: devices link in, get measured, planned, loaded
//   another page hosts          ->  link to it over WebRTC, serve as a device (workerMain)
//   the lease moves             ->  drop the old role, take the new one (a host drains first)
//
//   const c = new Contributor({ meetUrl, dev, name, page, hostKit, say, log })
//   await c.start()                 // measures, joins, takes whatever role the lease gives
//   c.role                          // 'joining' | 'device' | 'host'
//   await c.ask(ids, n)             // the host's answer path (PageFleet.generate)
//   c.stop()
//
// page    = the device page module (workerMain): the same code a device runs for the Python host
// hostKit = async () => ({ model, edges, makeLocal })  - only fetched when this page becomes host
// measure = async () => hostScore inputs (default: what the browser can tell without a probe)

import { MeetClient, hostScore } from './meetclient.mjs';
import { PageFleet } from './pagefleet.mjs';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function browserMeasure() {
  const nav = globalThis.navigator || {};
  const ua = nav.userAgent || '';
  const mobile = /iPhone|iPad|Android|Mobile/i.test(ua) || (nav.maxTouchPoints > 1 && /Macintosh/.test(ua));
  let webgpu = false, memoryMb = (nav.deviceMemory || 4) * 1024;
  try {
    const a = nav.gpu && await nav.gpu.requestAdapter();
    if (a) {
      webgpu = true;
      // the largest buffer the GPU allows is a floor for its memory (deviceMemory caps at 8 GB)
      memoryMb = Math.max(memoryMb, (a.limits && a.limits.maxBufferSize || 0) / 1048576);
    }
  } catch (e) {}
  let plugged = true;
  try { const b = nav.getBattery && await nav.getBattery(); if (b) plugged = b.charging || b.level > 0.95; } catch (e) {}
  return { webgpu, memoryMb, mobile, plugged };
}

export class Contributor {
  constructor({ meetUrl, dev, name = '', owner = '', code = '', ice = [], page, hostKit,
                measure = browserMeasure, say = () => {}, log = () => {}, fleetOpts = {},
                rescoreMs = 60000, relinkMs = 3000, WebSocketImpl }) {
    Object.assign(this, { meetUrl, dev, name, owner, code, ice, page, hostKit, measure, say, log,
                          fleetOpts, rescoreMs, relinkMs, WebSocketImpl });
    this.role = 'joining';
    this.fleet = null;
    this.link = null;            // device: the link to the host
    this.facts = null;           // what measure() found
    this.started = 0;
    this.stopped = false;
    this.gen = 0;                // bumps on every lease change: stale role loops stop
    this.rttMs = 100;
  }

  score() {
    if (!this.facts) return 0;
    const onlineMin = (Date.now() - this.started) / 60000;
    return hostScore({ ...this.facts, rttMs: this.rttMs, onlineMin });
  }

  async start() {
    this.started = Date.now();
    this.facts = await this.measure();
    this.meet = new MeetClient({ url: this.meetUrl, dev: this.dev, name: this.name, owner: this.owner,
                                 code: this.code, ice: this.ice, score: this.score(), say: this.say,
                                 WebSocketImpl: this.WebSocketImpl,
                                 onHost: (h) => this._onHost(h),
                                 onLink: (link, from) => this._onLink(link, from) });
    this.meet.onHandover = (m) => this._handover(m);
    await this.meet.ready;
    this.log({ event: 'contribute_joined', dev: this.dev, score: this.meet.score, facts: this.facts });
    // the score grows while the page stays online (a just-joined device ramps over 15 min);
    // a host that stepped down is at 0 at the meeting point until it says its score again
    this.rescore = setInterval(() => { if (!this.stopped) this.meet.score = this.score(); }, this.rescoreMs);
    return this;
  }

  // -- the lease moved ---------------------------------------------------------------
  _onHost({ dev, me, epoch, why }) {
    // the same host again under a new epoch (its lease lapsed and came straight back):
    // nothing changes for anyone - no relinking, no re-planning
    if (dev && dev === this.hostDev && ((me && this.role === 'host') || (!me && this.role === 'device'))) {
      this.log({ event: 'contribute_same_host', host: dev, epoch, why });
      return;
    }
    this.hostDev = dev;
    const g = ++this.gen;
    this.log({ event: 'contribute_host', host: dev, me, epoch, why });
    if (me) this._becomeHost(g);
    else { this._stopHosting(); if (dev) this._becomeDevice(g); else this.role = 'joining'; }
  }

  async _becomeHost(g) {
    this._dropLink();
    if (this.fleet) return;
    this.role = 'host';
    this.say('this device hosts the crew now');
    const kit = await this.hostKit();
    if (g !== this.gen || this.stopped) return;            // the lease moved while it loaded
    this.fleet = new PageFleet({ ...kit, say: this.say, log: this.log, ...this.fleetOpts });
    for (const [link, from] of this.pending || []) this.fleet.add(link, from);
    this.pending = [];
  }

  _onLink(link, from) {
    if (this.fleet) this.fleet.add(link, from);
    else (this.pending = this.pending || []).push([link, from]);   // host kit still loading
  }

  _stopHosting() {
    if (!this.fleet) return;
    this.log({ event: 'contribute_host_stopped', dev: this.dev });
    try { this.fleet.close(); } catch (e) {}
    // its devices relink to the new host now (instead of waiting out the 45 s silence)
    for (const d of this.fleet.devices.values()) { try { d.link.close(); } catch (e) {} }
    this.fleet = null;
  }

  async _becomeDevice(g) {
    this.role = 'device';
    this._dropLink();
    while (g === this.gen && !this.stopped) {
      try {
        const link = await this.meet.linkToHost();
        if (g !== this.gen || this.stopped) { link.close(); return; }
        this.link = link;
        this.say(`carrying work for host ${link.host}`);
        this.log({ event: 'contribute_linked', host: link.host });
        await this.page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => link, onStatus: this.say });
        this.log({ event: 'contribute_link_closed', host: link.host });
      } catch (e) {
        this.log({ event: 'contribute_link_failed', error: String(e && e.message || e) });
      }
      this.link = null;
      await sleep(this.relinkMs);                            // same host still: link again
    }
  }

  _dropLink() { if (this.link) { try { this.link.close(); } catch (e) {} this.link = null; } }

  // -- a better host is waiting: finish the answers in flight, then step down ------------
  async _handover(m) {
    this.log({ event: 'contribute_handover', to: m.to, drain_ms: m.drain_ms });
    const until = Date.now() + Math.max(0, (m.drain_ms || 0) - 2000);
    while (this.fleet && this.fleet.inFlight > 0 && Date.now() < until) await sleep(200);
    this.meet.release();
  }

  async ask(ids, n, opts) {
    if (!this.fleet) throw new Error('this device is not the host');
    return this.fleet.generate(ids, n, opts);
  }

  stop() {
    this.stopped = true; this.gen++;
    clearInterval(this.rescore);
    this._dropLink(); this._stopHosting();
    if (this.meet) this.meet.close();
  }
}
