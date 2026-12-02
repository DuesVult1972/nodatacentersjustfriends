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
//   await c.chat(messages, { maxTokens, onText })   // any page: asks whoever hosts, words stream back
//   c.contribute()                  // a visitor (contribute: false) starts carrying work / hosting
//   c.stop()
//
// hostKit() also returns { tok, chatPrompt } so the host can turn questions into word ids.
//
// page    = the device page module (workerMain): the same code a device runs for the Python host
// hostKit = async () => ({ model, edges, makeLocal })  - only fetched when this page becomes host
// measure = async () => hostScore inputs (default: what the browser can tell without a probe)

import { MeetClient, hostScore, crewSlug } from './meetclient.mjs';
import { PageFleet } from './pagefleet.mjs';
import { linkPair, encodeFrame, decodeFrame, toF16, fromF16 } from './pagehost.mjs';
const REPLY_START = '\n<<reply starts>>';           // = scout_tok.js REPLY_PREFIX

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// a device whose last test ran a layer at or under this many ms is in the fast pool (11-27:
// RTX 1.7 ms and Mac mini M4 6.7 ms per layer of the 30B)
export const FAST_MS_PER_LAYER = 4;

const gatheredIce = (pc, ms = 3000) => new Promise((r) => {
  if (pc.iceGatheringState === 'complete') return r();
  const t = setTimeout(r, ms);
  pc.addEventListener('icegatheringstatechange', () => { if (pc.iceGatheringState === 'complete') { clearTimeout(t); r(); } });
});

// friends-only crews (11-27, docs/PRIVACY.md): the crew's name is a hash of a code the friends
// share, so nobody without the code can find it or join it
export async function privateCrewOf(code) {
  const norm = String(code || '').trim().toLowerCase();
  if (norm.length < 8) return '';
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode('ndcjf-crew:' + norm)));
  return 'p_' + [...h.slice(0, 8)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
export function newCrewCode() {
  const words = 'amber brave cedar delta ember fable grove harbor iris juniper kestrel lumen maple nova orchid pine quill raven sage tide umber violet willow yarrow zephyr'.split(' ');
  const r = crypto.getRandomValues(new Uint32Array(7));
  return [...r.slice(0, 6)].map((x) => words[x % words.length]).join('-') + '-' + (r[6] % 10000);   // ~41 bits
}

// Scout or the crew (the Python host's rule, mesh/friends.py route): quick questions go to
// Scout, which runs whole on the asking device (its words never leave it); long ones, ones that
// ask for deeper work, or "ask the crew" go to the crew
const ROUTE_WORDS = 60;
const DEEP = ['plan', 'strategy', 'analyze', 'analyse', 'compare', 'research', 'step by step', 'in depth', 'detailed',
              'essay', 'report', 'write code', 'debug', 'proof', 'itinerary', 'business plan', 'outline'];
const ASK_CREW = /\b(ask|call|get|bring)( in)? the crew\b|\bthink (really )?hard\b/i;
const ASK_SCOUT = /\bjust (you|scout)\b|\bquick answer\b|\bno crew\b/i;
export function scoutRoute(text) {
  if (ASK_SCOUT.test(text)) return ['scout', 'you asked Scout to answer'];
  if (ASK_CREW.test(text)) return ['crew', 'you asked for the crew'];
  const words = text.split(/\s+/).filter(Boolean).length;
  if (words >= ROUTE_WORDS) return ['crew', `a long request (${words} words)`];
  const low = text.toLowerCase();
  for (const k of DEEP) if (new RegExp('\\b' + k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b').test(low)) return ['crew', `it asks for deeper work ("${k}")`];
  return ['scout', 'a quick one Scout can handle'];
}

// how much of this device its owner lends (11-27, checklist "contributor control"): 1, 0.5, 0.25
export function lendShare() {
  try { const s = +localStorage.getItem('ndc_share'); if (s > 0 && s <= 1) return s; } catch (e) {}
  return 1;
}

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
  // 11-26: real numbers when this device has been tested (its device page keeps the last
  // test): speed per layer and the memory it really held; round trip to the site measured now
  const out = { webgpu, memoryMb, mobile, plugged };
  try {
    const t = JSON.parse(localStorage.getItem('qm_probe') || 'null');
    if (t && Date.now() - t.t < 7 * 864e5) {
      if (t.ms_per_layer > 0) out.msPerLayer = t.ms_per_layer;
      if (t.tested_mb > 0) out.memoryMb = t.tested_mb;
    }
  } catch (e) {}
  try {
    const t0 = performance.now();
    await fetch('/healthz', { cache: 'no-store' });
    out.rttMs = Math.round(performance.now() - t0);
  } catch (e) {}
  return out;
}

// Fair share (11-27, checklist "Contribution and fairness"): the host answers a few questions
// at once (one crew tops out near 4 at a time on the 11-26 benchmarks). Past that, questions
// wait in line: people whose devices carry work for this crew go first, then visitors, in the
// order they asked; nobody has more than one question running and one waiting (no one person
// fills the crew).
export class FairQueue {
  // 11-27: per person 5 = a Deep Brief's wave of 4 parts + 1 waiting (the crew runs 4 at once anyway)
  // 12-02 (Butch, alpha: one person's Deep Brief held every slot while others waited): a free slot goes
  // to whoever has the fewest answers running (then contributors, then who asked first), so a newcomer
  // gets the next slot that frees instead of waiting out a whole wave. Alone, a brief still uses all 4.
  constructor(slots = 4, perAsker = 5) { this.slots = slots; this.perAsker = perAsker; this.running = 0; this.waiting = []; this.mine = new Map(); this.runningBy = new Map(); }
  get queued() { return this.waiting.length; }
  _order() {
    const r = (w) => this.runningBy.get(w.asker) || 0;
    this.waiting.sort((a, b) => r(a) - r(b) || b.priority - a.priority || a.seq - b.seq);
  }
  async run(asker, priority, fn, onWait) {
    const n = this.mine.get(asker) || 0;
    if (n >= this.perAsker) throw new Error('your earlier question is still being answered; one at a time, please');
    this.mine.set(asker, n + 1);
    try {
      if (this.running < this.slots && !this.waiting.length) this.running++;
      else {
        await new Promise((ok) => {
          this.waiting.push({ asker, priority, ok, at: Date.now(), seq: (this.seq = (this.seq || 0) + 1) });
          this._order();
          if (onWait) onWait(this.waiting.findIndex((w) => w.ok === ok) + 1);
        });
      }
      this.runningBy.set(asker, (this.runningBy.get(asker) || 0) + 1);
      try { return await fn(); }
      finally {
        const k = (this.runningBy.get(asker) || 1) - 1;
        if (k) this.runningBy.set(asker, k); else this.runningBy.delete(asker);
        this.running--; this._next();
      }
    } finally {
      const m = (this.mine.get(asker) || 1) - 1;
      if (m) this.mine.set(asker, m); else this.mine.delete(asker);
    }
  }
  _next() { this._order(); while (this.running < this.slots && this.waiting.length) { this.running++; this.waiting.shift().ok(); } }
}

export class Contributor {
  constructor({ meetUrl, dev, name = '', owner = '', code = '', ice = [], page, hostKit, contribute = true, selfServe = true,
                measure = browserMeasure, say = () => {}, log = () => {}, fleetOpts = {},
                rescoreMs = 60000, relinkMs = 3000, WebSocketImpl, crewUrl = '', model = 'default', privateCrew = '', askKit = null }) {
    this.contributing = contribute;
    this.selfServe = selfServe;
    Object.assign(this, { meetUrl, dev, name, owner, code, ice, page, hostKit, measure, say, log,
                          fleetOpts, rescoreMs, relinkMs, WebSocketImpl, crewUrl, model: model || 'default', privateCrew, askKit });
    this.role = 'joining';
    this.fleet = null;
    this.link = null;            // device: the link to the host
    this.facts = null;           // what measure() found
    this.started = 0;
    this.stopped = false;
    this.gen = 0;                // bumps on every lease change: stale role loops stop
    this.queue = new FairQueue();
    this.rttMs = 100;
  }

  score() {
    if (!this.facts || !this.contributing) return 0;
    const onlineMin = (Date.now() - this.started) / 60000;
    return hostScore({ rttMs: this.rttMs, ...this.facts, onlineMin });
  }

  async start() {
    this.started = Date.now();
    this.facts = await this.measure();
    this.refacts = setInterval(async () => { try { this.facts = await this.measure(); } catch (e) {} }, 10 * 60000);
    await this._join(await this._findCrew());
    this.log({ event: 'contribute_joined', dev: this.dev, crew: this.crew, score: this.meet.score, facts: this.facts });
    // the host tells its meeting point whether its crew answers and how busy it is: the
    // directory sends visitors to the least busy ready crew (11-27, crews)
    this.statusTimer = setInterval(() => {
      // 11-27: a host still loading its kit says so (it used to be silent until its crew existed)
      if (this.role === 'host' && !this.fleet && this.meet) { this.meet.status({ ready: false, inFlight: 0, phase: 'the host is loading the model’s first and last layer' }); return; }
      if (this.role !== 'host' || !this.fleet || !this.meet) return;
      // with the work each device did since the last status (contribution credit, 11-27)
      const { work, served } = this.fleet.takeWork();
      const byDev = {};
      for (const [name, w] of Object.entries(work)) {
        const dev = name === '@host' || name.endsWith(' (host)') ? this.dev : name;
        const t = byDev[dev] || (byDev[dev] = { words: 0, layer_words: 0 });
        t.words = Math.max(t.words, w.words); t.layer_words += w.layer_words;
      }
      // 11-27: the crew's devices and what it is doing, for everyone's device tiles and status
      const gear = [...this.fleet.devices.values()].slice(0, 40).map((d) => ({
        dev: d.name.endsWith(' (host)') ? this.dev : d.name, host: !!d.reserve, layers: d.loaded || null,
        state: this.fleet.stages.includes(d.stage) ? 'serving' : 'standby', kind: d.measured ? d.measured.kind : null,
        ms_per_layer: d.measured ? d.measured.ms_per_layer : null, memory_mb: d.measured && d.measured.mem ? d.measured.mem.tested_mb : null,
        // how far its layer download is (got/total and the rate), while loading
        progress: d.stage.progress && Date.now() - d.stage.progress.t < 30000 ? (({ got, total, got0, t0, t }) => ({ got, total, rate: t > t0 ? Math.round((got - got0) / ((t - t0) / 1000)) : 0 }))(d.stage.progress) : null }));
      this.meet.status({ ready: !!this.fleet.coordinator, inFlight: this.fleet.inFlight, work: byDev, served, gear, phase: String(this.fleet.status || '').slice(0, 120) });
    }, 5000);
    // the score grows while the page stays online (a just-joined device ramps over 15 min);
    // a host that stepped down is at 0 at the meeting point until it says its score again
    this.rescore = setInterval(() => { if (!this.stopped) this.meet.score = this.score(); }, this.rescoreMs);
    return this;
  }

  // -- crews (11-27, checklist "Scaling") ---------------------------------------------
  // memory this device offers a crew (its tested memory; no graphics chip = none)
  // 11-27: times the share of it the owner chose to lend (all, half, a quarter)
  memOffer() { return this.contributing && this.facts && this.facts.webgpu ? Math.round((this.facts.memoryMb || 0) * lendShare()) : 0; }

  // speed pool (11-27, Butch: "slow devices get pooled with slow devices, fast with fast"): from
  // this device's last test (time per layer), else its graphics chip and memory. A contributor's
  // questions go to its own crew, so fast contributors get fast crews.
  // 11-29 (Butch: "fast contributors get faster crews"): who goes first in this host's line.
  // 2 = a fast device carrying work for this crew, 1 = any other device helping, 0 = asking only
  _priority(from) {
    const d = this.fleet && this.fleet.devices.get(from);
    if (!d) return 0;
    const m = d.measured || {};
    return m.kind === 'desktop' && m.ms_per_layer > 0 && m.ms_per_layer <= FAST_MS_PER_LAYER ? 2 : 1;
  }

  speedTier() {
    const f = this.facts || {};
    if (!f.webgpu) return 'slow';
    if (f.msPerLayer > 0) return f.msPerLayer <= FAST_MS_PER_LAYER ? 'fast' : 'slow';
    return (f.memoryMb || 0) >= 12000 ? 'fast' : 'slow';
  }

  // what this device has done for the network (counted by the hosts it served)
  async stats() {
    if (!this.crewUrl) return null;
    const u = this.crewUrl.replace(/\/crew(\?|$)/, '/stats$1');
    const r = await fetch(`${u}${u.includes('?') ? '&' : '?'}dev=${encodeURIComponent(this.dev)}`, { cache: 'no-store' });
    return r.ok ? r.json() : null;
  }

  // the directory picks the crew: a contributing device joins the crew still forming, a
  // visitor's questions go to the least busy ready crew. No directory (older Worker, a
  // test) = the first crew, as before crews existed.
  async _findCrew() {
    // a friends-only crew: its members' devices and questions stay in it; the directory is
    // never asked (it doesn't know the crew exists)
    if (this.privateCrew) return this.privateCrew;
    if (!this.crewUrl) return '';
    let prev = '';
    try { prev = localStorage.getItem(this._crewKey()) || ''; } catch (e) {}
    const q = new URLSearchParams({ dev: this.dev, role: this.contributing ? 'device' : 'visitor', mem: String(this.memOffer()), prev });
    if (this.contributing) q.set('tier', this.speedTier());
    if (this.contributing && this.facts && this.facts.mobile) q.set('phone', '1');   // 12-01: phones help, never start crews
    // 11-29: the friend whose invite link brought this device (credited once, when it first helps)
    if (this.contributing) { try { const ref = localStorage.getItem('ndc_ref'); if (ref) q.set('ref', ref); } catch (e) {} }
    if (this.model !== 'default') q.set('model', this.model);
    try {
      const r = await fetch(`${this.crewUrl}${this.crewUrl.includes('?') ? '&' : '?'}${q}`, { cache: 'no-store' });
      const j = await r.json();
      if (j.crew) { this.log({ event: 'crew_assigned', crew: j.crew, why: j.why }); return j.crew; }
    } catch (e) { this.log({ event: 'crew_lookup_failed', error: String(e && e.message || e) }); }
    return prev || (this.model !== 'default' ? crewSlug(this.model) : '');
  }

  _crewKey() { return this.model === 'default' ? 'ndc_crew' : 'ndc_crew:' + this.model; }

  async _join(crew) {
    this.crew = crew;
    if (crew && this.contributing) { try { localStorage.setItem(this._crewKey(), crew); } catch (e) {} }
    this.meet = new MeetClient({ url: this.meetUrl, dev: this.dev, name: this.name, owner: this.owner,
                                 code: this.code, ice: this.ice, score: this.score(), say: this.say,
                                 WebSocketImpl: this.WebSocketImpl, crew, role: this.contributing ? 'device' : 'visitor', mem: this.memOffer(), tier: this.contributing ? this.speedTier() : '', model: this.model,
                                 onHost: (h) => this._onHost(h),
                                 onLink: (link, from) => this._onLink(link, from),
                                 onChat: (link, from) => this._serveChat(link, from) });
    this.meet.onHandover = (m) => this._handover(m);
    this.meet.onMove = (m) => this.moveTo(m.crew, m.why);
    this.meet.onBans = (bans) => { this.bans = bans; if (this.fleet) this.fleet.setBans(bans); };
    await this.meet.ready;
  }

  // leave this crew's meeting point and join another (a merge, or Contribute pressed and
  // the directory wants this device elsewhere). Saved layers stay on the device.
  async moveTo(crew, why = '') {
    if (!crew || crew === this.crew || this.stopped || this.moving) return;
    this.moving = true;
    try {
      this.log({ event: 'crew_move', from: this.crew, to: crew, why });
      this.say(`moving to crew ${crew}${why ? ' (' + why + ')' : ''}`);
      this.gen++;
      this._dropLink(); this._dropChat(); this._stopHosting();
      if (this.role === 'host') { try { this.meet.release(); } catch (e) {} }
      this.role = this.contributing ? 'joining' : 'visitor';
      this.hostDev = null;
      try { this.meet.close(); } catch (e) {}
      await this._join(crew);
      if (this.onRole) this.onRole(this.role, null);
    } finally { this.moving = false; }
  }

  // -- the lease moved ---------------------------------------------------------------
  _onHost({ dev, me, epoch, why, force = false }) {
    // the same host again under a new epoch (its lease lapsed and came straight back):
    // nothing changes for anyone - no relinking, no re-planning
    // 12-01 (test: answers restarted, then garbled, while the host's lease lapsed and came back):
    // people asking keep their link too (they were treated as if the host had changed)
    if (dev && dev === this.hostDev && ((me && this.role === 'host') || (!me && (this.role === 'device' || this.role === 'visitor')))) {
      this.log({ event: 'contribute_same_host', host: dev, epoch, why });
      return;
    }
    // 11-27: "no host" right after the meeting point comes back (the lease ran out while it
    // was gone): the host keeps its crew for a while and claims the lease again; only if
    // someone else gets it, or nobody does in 30 s, does the crew stop
    // 12-01 (outage test, 1 run in 3: a visitor's question died with "the host changed" in that
    // blip): someone asking keeps their link through it too
    if (!dev && !force && ((this.role === 'host' && this.fleet) || (this.role === 'device' && this.link) || (this.role === 'visitor' && this.chatLink && this.hostDev))) {
      this.log({ event: 'contribute_host_grace', epoch, why });
      clearTimeout(this.graceTimer);
      const g0 = this.gen;
      this.graceTimer = setTimeout(() => {
        const still = this.role === 'host' ? this.meet && this.meet.host !== this.dev : this.meet && this.meet.host !== this.hostDev;
        if (this.gen === g0 && still) this._onHost({ dev: this.meet.host || null, me: !!this.meet && this.meet.host === this.dev, epoch, why: 'grace over', force: true });
      }, 30000);
      return;
    }
    clearTimeout(this.graceTimer);
    this.hostDev = dev;
    const g = ++this.gen;
    this.log({ event: 'contribute_host', host: dev, me, epoch, why });
    this._dropChat();                                       // asks go to the new host
    if (me) this._becomeHost(g);
    else {
      this._stopHosting();
      if (dev && this.contributing) this._becomeDevice(g); else this.role = this.contributing ? 'joining' : 'visitor';
    }
    if (this.onRole) this.onRole(this.role, dev);
  }

  // a visitor presses Contribute: say a score (may become host) and serve the current host
  contribute() {
    if (this.contributing) return;
    this.contributing = true;
    this.started = Date.now();
    this.meet.setRole('device', this.memOffer(), this.speedTier());
    // the directory may want this device in a crew that is still forming
    if (this.crewUrl) this._findCrew().then((c) => { if (c && c !== this.crew && !this.stopped) this.moveTo(c, 'joining a crew that needs devices'); });
    this.meet.score = this.score();
    const host = this.meet.host;
    if (host && host !== this.dev) { this.hostDev = host; this._becomeDevice(++this.gen); }
    if (this.onRole) this.onRole(this.role, host);
  }

  async _becomeHost(g) {
    this._dropLink();
    if (this.fleet) return;
    this.role = 'host';
    this.say('this device hosts the crew now');
    let kit;
    try {
      kit = await this.hostKit(this.model);
    } catch (e) {
      // 11-26: a host that can't load its kit must not sit on the lease (two pages did, on
      // /p, when the site refused their requests): step down and let another device host
      this.log({ event: 'contribute_host_failed', error: String(e && e.message || e) });
      this.say('could not start hosting (' + String(e && e.message || e).slice(0, 80) + '); stepping down');
      if (g === this.gen && !this.stopped) {
        this.role = 'joining';
        this.meet.release();
        setTimeout(() => { if (!this.stopped) this.meet.score = this.score(); }, 120000);
      }
      return;
    }
    if (g !== this.gen || this.stopped) return;            // the lease moved while it loaded
    this.kit = kit;
    this.fleet = new PageFleet({ model: kit.model, edges: kit.edges, makeLocal: kit.makeLocal,
                                 say: this.say, log: this.log, onBan: (dev, ms) => this.meet.ban(dev, ms), ...this.fleetOpts });
    if (this.bans) this.fleet.setBans(this.bans);
    // 11-28 (live: the crew said "ready" and answered nothing for hours): before a crew is ready it
    // answers one known question; a wrong answer is never shown as ready
    try {
      const { tok, chatPrompt } = kit;
      this.fleet.health = {
        ids: tok.encode(chatPrompt([{ role: 'user', content: 'What is the capital of France? Answer with one word.' }])),
        text: (toks) => { const d = tok.decoder(); return toks.map((t) => d(t)).join(''); },
        check: (t) => /paris/i.test(t),
        // 12-01 (Butch: plans "need to be tested", not estimated): a chain is timed on real words
        speedIds: tok.encode(chatPrompt([{ role: 'user', content: 'Count from 1 to 40, separated by commas.' }])),
      };
    } catch (e) { /* no tokenizer here: no check */ }
    // words stay on the asker's device, no extra trip: devices call askers back through here
    this.askerLinks = this.askerLinks || new Map();          // 'a:<dev>' -> send(json)
    this.directSessions = this.directSessions || new Map();  // session -> send(json)
    this.fleet.onAskerSignal = (to, msg) => { const f = this.askerLinks.get(to); if (f) f(msg); };
    this.directLinks = this.directLinks || new Map();        // session -> the asker's link (binary frames)
    this.fleet.onAskerFrame = (id, frame) => { const l = this.directLinks.get(id.split(':')[0]); if (l) { try { l.send(frame); } catch (e) {} } };
    this.fleet.onAskerError = (h) => {
      const sid = String(h.id || '').split(':')[0];
      const f = this.directSessions.get(sid);
      if (f) f({ op: 'step_error', id: h.id, error: h.error || 'a device failed' });
    };
    for (const [link, from] of this.pending || []) this.fleet.add(link, from);
    this.pending = [];
    // 11-26: the hosting device can carry layers too: its own device page on an in-page link.
    // 11-27: held in reserve - used only while the other devices can't hold the model
    if (this.selfServe !== false && this.page && this.page.workerMain) {
      const [hostEnd, devEnd] = linkPair(0);
      this.selfLink = hostEnd;
      // its troubles show in the log (11-27: a stuck share was invisible)
      this.page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => devEnd,
                             onStatus: (t) => { if (/error|fail|lost|stopped|out of memory|check/i.test(String(t))) this.log({ event: 'host_device', t: String(t).slice(0, 160) }); } })
        .catch((e) => this.log({ event: 'contribute_self_failed', error: String(e && e.message || e) }));
      this.fleet.add(hostEnd, `${this.name || this.dev} (host)`, { reserve: true });
    }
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
    for (const l of this.chatLinks || []) { try { l.close(); } catch (e) {} }   // askers re-ask the new host
    if (this.selfLink) { try { this.selfLink.close(); } catch (e) {} this.selfLink = null; }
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
    const until = Date.now() + 900000;     // the meeting point keeps extending while we're busy, then moves anyway at 15 min
    // 12-01: idle for 20 s, not just this instant: a Deep Brief pauses between waves
    const busy = () => this.fleet && (this.fleet.inFlight > 0 || Date.now() - (this.fleet.lastBusy || 0) < 20000);
    while (busy() && Date.now() < until) await sleep(200);
    this.meet.release();
  }

  async ask(ids, n, opts) {
    if (!this.fleet) throw new Error('this device is not the host');
    return this.fleet.generate(ids, n, opts);
  }

  // -- chat: whoever hosts answers; words stream back over a WebRTC link ----------------
  async _answer(messages, maxTokens, { onText, onRestart } = {}) {
    const { tok, chatPrompt } = this.kit;
    const ids = tok.encode(chatPrompt(messages));
    let dec = tok.decoder(), text = '';
    await this.fleet.generate(ids, maxTokens, {
      onToken: (t) => { const w = dec(t); text += w; if (onText) onText(w, text); },
      onRestart: () => { dec = tok.decoder(); text = ''; if (onRestart) onRestart(); },
    });
    return text;
  }

  _serveChat(link, from) {
    (this.chatLinks = this.chatLinks || new Set()).add(link);
    link.binaryType = 'arraybuffer';
    const send = (m) => { try { link.send(JSON.stringify(m)); } catch (e) {} };
    const busy = new Set();
    // words stay on the asker's device (11-27): private sessions run only the middle of the model
    const sessions = new Map();          // session -> { id, co, crew, done, at }
    const endSession = (sid) => { const ss = sessions.get(sid); if (ss) { sessions.delete(sid); ss.done(); } };
    let gone = false;                    // 12-02: closed or replaced: questions still in line for it don't start
    link.addEventListener('close', () => { gone = true; });
    const dropAll = () => { gone = true; for (const sid of [...sessions.keys()]) { this.directSessions && this.directSessions.delete(sid); this.directLinks && this.directLinks.delete(sid); endSession(sid); } };
    link.addEventListener('close', () => { this.chatLinks.delete(link); if (this.askerLinks && this.askerLinks.get('a:' + from) === send) this.askerLinks.delete('a:' + from); dropAll(); });
    // 12-02 (live: an iPad's link to the meeting point dropped mid Deep Brief; the host never heard its
    // relayed link close, kept its 4 parts counted as running, and turned the retries away "one at a
    // time"): a device has one link to the host at a time, so a newer one ends what the older carried
    this.chatByDev = this.chatByDev || new Map();
    const prev = this.chatByDev.get(from);
    if (prev && prev.link !== link) { this.log({ event: 'chat_link_replaced', from, carried: prev.count() }); prev.drop(); }
    this.chatByDev.set(from, { link, count: () => sessions.size, drop: () => { dropAll(); try { link.close(); } catch (e) {} } });
    link.addEventListener('close', () => { const cur = this.chatByDev.get(from); if (cur && cur.link === link) this.chatByDev.delete(from); });
    const idle = setInterval(() => {                 // the limit is read each time (tests shorten it)
      const idleMs = this.pvIdleMs || 120000;
      // a direct session's steps never pass through here, so quiet means nothing: it ends when the
      // asker says so, when its link closes, or after 10 minutes of no word from it at all
      for (const [sid, ss] of sessions) if (Date.now() - ss.at > (this.directSessions && this.directSessions.has(sid) ? Math.max(600000, idleMs) : idleMs)) endSession(sid);
    }, 1000);
    link.addEventListener('close', () => clearInterval(idle));
    const sendFrame = (h, f32) => { try { link.send(encodeFrame(h, f32 ? new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength) : undefined)); } catch (e) {} };
    const onFrame = async (buf) => {
      const { header: h, blob } = decodeFrame(buf);
      if (h.op !== 'fwd') return;
      const ss = sessions.get(h.session);
      if (!ss || !this.fleet) return sendFrame({ op: 'error', id: h.id, error: 'no such conversation here', restart: true });
      ss.at = Date.now();
      try {
        const X = new Float32Array(blob.slice().buffer);
        const n = Math.max(1, +h.n || 1), H = X.length / n;
        const out = await this.fleet.forwardHidden(ss, +h.pos || 0, X, n);
        sendFrame({ op: 'out', id: h.id }, out.subarray((n - 1) * H, n * H));     // only the last row goes back
      } catch (e) {
        sendFrame({ op: 'error', id: h.id, error: String(e && e.message || e), restart: !!(e && e.restart) });
      }
    };
    link.onmessage = async (ev) => {
      const raw = ev.data;
      if (typeof raw !== 'string') {
        const buf = raw instanceof ArrayBuffer ? raw : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
        if (new Uint8Array(buf)[0] !== 0x7b) return onFrame(buf);          // a binary frame, not '{'
      }
      let m; try { m = JSON.parse(typeof raw === 'string' ? raw : new TextDecoder().decode(raw)); } catch (e) { return; }
      // 11-29 (live: Deep Brief's brief cut off mid-word): on the direct path the host never sees
      // the steps, so the asker says it's still there; without this the host ended the session
      // after 2 minutes and wiped the devices' memory of it mid-answer
      if (m.op === 'alive') { const ss = sessions.get(m.session); if (ss) ss.at = Date.now(); return; }
      if (m.op === 'end') {
        const ss = sessions.get(m.session);
        if (ss && ss.co && this.fleet && m.words > 0) this.fleet._credit(ss.crew || [], Math.min(+m.words || 0, 4000));   // direct: the asker counts its words
        this.directSessions && this.directSessions.delete(m.session); this.directLinks && this.directLinks.delete(m.session);
        return endSession(m.session);
      }
      if (m.op === 'rtc') {                // an asker linking to the chain's first or last device
        const ss = [...sessions.values()].find((x) => x.co);
        if (ss && this.fleet) this.fleet.relayFromAsker('a:' + from, m, ss);
        return;
      }
      if (m.op === 'begin' && /^[a-z0-9]{6,40}$/.test(m.session || '') && !sessions.has(m.session)) {
        const helps = !!(this.fleet && this.fleet.devices.has(from));
        const ss = { id: m.session, at: Date.now(), co: null, crew: null, done: () => {} };
        try {
          await this.queue.run(from, this._priority(from), () => new Promise((done) => {
            const fleet = this.fleet;
            if (gone) { done(); return; }
            if (!fleet) { done(); return send({ op: 'error', id: m.id, error: 'this page stopped hosting' }); }
            fleet.inFlight += 1;
            fleet.lastBusy = Date.now();
            ss.done = () => { fleet.inFlight -= 1; fleet.lastBusy = Date.now(); done(); };
            ss.at = Date.now();
            sessions.set(m.session, ss);
            const chain = m.direct ? fleet.directChain(ss) : null;
            if (chain) {
              this.askerLinks.set('a:' + from, send);
              this.directSessions.set(m.session, send);
              this.directLinks.set(m.session, link);
            }
            send({ op: 'go', id: m.id, ...(chain ? { chain } : m.direct ? { nodirect: fleet.directWhyNot() } : {}) });
          }).then(() => this.fleet && this.fleet.endHidden(ss)), (pos) => send({ op: 'queued', id: m.id, position: pos }));
        } catch (e) { send({ op: 'error', id: m.id, error: String(e && e.message || e) }); }
        return;
      }
      if (m.op !== 'ask' || busy.has(m.id)) return;
      busy.add(m.id);
      this.log({ event: 'chat_ask', from, id: m.id });
      try {
        // 11-26: a host still loading its kit (the edges take ~90 s) holds questions instead
        // of turning them away; only a page that really stopped hosting says so
        const until = Date.now() + 5 * 60000;
        while ((!this.kit || !this.fleet) && this.role === 'host' && Date.now() < until) await sleep(250);
        if (!this.fleet || !this.kit) throw new Error(this.role === 'host' ? 'the host is still starting' : 'this page stopped hosting');
        // contributors (their device carries work for this crew) go first in line
        const helps = !!(this.fleet && this.fleet.devices.has(from));
        const text = await this.queue.run(from, this._priority(from), () => this._answer(m.messages, Math.min(+m.max_tokens || 400, 1200), {
          onText: (w) => send({ op: 'text', id: m.id, w }),
          onRestart: () => send({ op: 'restart', id: m.id }),
        }), (pos) => send({ op: 'queued', id: m.id, position: pos }));
        send({ op: 'done', id: m.id, n: text.length });
      } catch (e) {
        send({ op: 'error', id: m.id, error: String(e && e.message || e) });
      } finally { busy.delete(m.id); }
    };
  }

  // words stay on this device (11-27, docs/PRIVACY.md): this page turns the question into
  // numbers and the crew's numbers back into words itself; the host and the devices only ever
  // get the numbers in the middle of the model. askKit() -> { tok, chatPrompt, edges }.
  // one dispatcher per link: listeners return true when a message was theirs; the link's own
  // handler (set before any listener) gets the rest
  _listen(link, fn) {
    if (!link._pvListeners) {
      link._pvListeners = new Set();
      const base = link.onmessage;
      link.onmessage = (ev) => { for (const f of link._pvListeners) { try { if (f(ev)) return; } catch (e) {} } if (base) base(ev); };
    }
    link._pvListeners.add(fn);
    return () => link._pvListeners.delete(fn);
  }

  async _askPrivate(link, messages, maxTokens, { onText, onQueued } = {}) {
    if (!this.askKitP) this.askKitP = this.askKit(this.model);
    const { tok, chatPrompt, edges } = await this.askKitP;
    const H = edges.hidden;
    link.binaryType = 'arraybuffer';
    const session = 'pv' + Math.random().toString(36).slice(2, 12);
    const beginId = Math.random().toString(36).slice(2);
    let nextId = 1;
    const waits = new Map();
    let goOk, goBad;
    const go = new Promise((ok, bad) => { goOk = ok; goBad = bad; });
    const fail = (e) => { goBad(e); for (const w of waits.values()) w.bad(e); waits.clear(); };
    // 11-29 (live: 4 questions at once hung): every question listens on the shared link through
    // one dispatcher; a question that finishes removes only its own listener
    const unlisten1 = this._listen(link, (ev) => {
      const raw = ev.data;
      if (typeof raw !== 'string') {
        const buf = raw instanceof ArrayBuffer ? raw : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
        if (new Uint8Array(buf)[0] !== 0x7b) {
          const { header: h, blob } = decodeFrame(buf);
          // 12-02: the chain's answer passed on by the host (its own slot was the last device)
          if (h.op === 'forward' && this._pvWaits && this._pvWaits.has(h.id)) { this._pvFrame(buf); return true; }
          const w = waits.get(h.id);
          if (!w || h.session && h.session !== session) return false;
          waits.delete(h.id);
          if (h.op === 'out') w.ok(new Float32Array(blob.slice().buffer));
          else w.bad(Object.assign(new Error(h.error || 'the crew failed'), { restart: !!h.restart }));
          return true;
        }
      }
      let m; try { m = JSON.parse(typeof raw === 'string' ? raw : new TextDecoder().decode(raw)); } catch (e) { return false; }
      if (m.id !== beginId) return false;
      if (m.op === 'go') goOk(m);
      else if (m.op === 'queued') { if (onQueued) onQueued(m.position); }
      else if (m.op === 'error') goBad(new Error(m.error));
      return true;
    });
    const onClose = () => fail(new Error('the link to the host dropped'));
    link.addEventListener('close', onClose);
    const fwd = (pos, X, n) => new Promise((ok, bad) => {
      const id = beginId + ':' + (nextId++);         // unique across asks sharing this link
      waits.set(id, { ok, bad });
      link.send(encodeFrame({ op: 'fwd', id, session, pos, n }, new Uint8Array(X.buffer, X.byteOffset, X.byteLength)));
    });
    // direct mode: links to the chain's first and last device, set up through the host
    const me = 'a:' + this.dev;
    const pcs = [];
    let firstLink = null, chain = null, words = 0, alive = null;
    const answers = new Map();           // sid -> resolve(answer sdp)
    // 11-29 (live: Deep Brief's 4 parts at once never finished): the last device answers all of
    // this page's questions over ONE link it opens back to us, so the waiting replies are shared
    // by every question this page asks, not kept per question
    const directWaits = this._pvWaits || (this._pvWaits = new Map());   // reply id -> { ok, bad }
    const onDirectFrame = this._pvFrame || (this._pvFrame = (data) => {
      const buf = data instanceof ArrayBuffer ? data : data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
      const { header: h, blob } = decodeFrame(buf);
      const w = directWaits.get(h.id);
      if (!w) return;
      directWaits.delete(h.id);
      if (h.ok === false) w.bad(Object.assign(new Error(h.error || 'the crew failed'), { restart: true }));
      else w.ok(fromF16(new Uint16Array(blob.slice().buffer)));
    });
    const rtc = (m) => link.send(JSON.stringify({ op: 'rtc', ...m }));
    const acceptOffer = async (m) => {      // the last device calls back with the chain's output
      const pc = new RTCPeerConnection({ iceServers: this.ice || [] });
      (this._pvReplyPcs = this._pvReplyPcs || []).push(pc);   // shared by this page's questions
      pc.ondatachannel = (ev) => { const dc = ev.channel; dc.binaryType = 'arraybuffer'; dc.onmessage = (e) => { if (typeof e.data !== 'string') onDirectFrame(e.data); }; };
      await pc.setRemoteDescription({ type: 'offer', sdp: m.sdp });
      await pc.setLocalDescription(await pc.createAnswer());
      await gatheredIce(pc);
      rtc({ to: m.from, kind: 'answer', sid: m.sid, sdp: pc.localDescription.sdp });
    };
    const openTo = async (dev) => {          // this page calls the first device
      if (this.failNextOpen > 0) { this.failNextOpen--; await new Promise((r) => setTimeout(r, 300)); throw new Error('test: the first device did not answer'); }
      const pc = new RTCPeerConnection({ iceServers: this.ice || [] });
      (this._pvFirstPcs = this._pvFirstPcs || []).push(pc);   // shared by this page's questions
      const dc = pc.createDataChannel('relay', { ordered: true });
      dc.binaryType = 'arraybuffer';
      const sid = Math.random().toString(36).slice(2);
      await pc.setLocalDescription(await pc.createOffer());
      await gatheredIce(pc);
      const sdp = await new Promise((ok, bad) => { answers.set(sid, ok); rtc({ to: dev, kind: 'offer', sid, sdp: pc.localDescription.sdp, purpose: 'relay' }); setTimeout(() => bad(new Error('the first device did not answer')), 15000); });
      await pc.setRemoteDescription({ type: 'answer', sdp });
      await new Promise((ok, bad) => { if (dc.readyState === 'open') return ok(); dc.onopen = () => ok(); setTimeout(() => bad(new Error('no link to the first device')), 15000); });
      return dc;
    };
    const unlisten2 = this._listen(link, (ev) => {
      const raw = ev.data;
      if (typeof raw === 'string' || (raw && new Uint8Array(raw instanceof ArrayBuffer ? raw : raw.buffer)[0] === 0x7b)) {
        let m; try { m = JSON.parse(typeof raw === 'string' ? raw : new TextDecoder().decode(raw)); } catch (e) { return false; }
        if (m.op === 'rtc' && m.kind === 'answer' && answers.has(m.sid)) { const f = answers.get(m.sid); answers.delete(m.sid); f(m.sdp); return true; }
        if (m.op === 'rtc' && m.kind === 'offer' && chain && m.from === chain.last) {
          this._pvOffers = this._pvOffers || new Set();
          if (!this._pvOffers.has(m.sid)) { this._pvOffers.add(m.sid); acceptOffer(m).catch(() => {}); }
          return true;
        }
        if (m.op === 'step_error' && directWaits.has(m.id)) { const w = directWaits.get(m.id); directWaits.delete(m.id); w.bad(Object.assign(new Error(m.error), { restart: true })); return true; }
      }
      return false;
    });
    let stepNo = 0;
    const fwdDirect = (pos, X, n, ms = 30000) => new Promise((ok, bad) => {
      const rid = session + ':' + (++stepNo);
      const t = setTimeout(() => { directWaits.delete(rid); bad(Object.assign(new Error(`the crew did not answer in ${Math.round(ms / 1000)} s`), { restart: true })); }, ms);
      directWaits.set(rid, { ok: (v) => { clearTimeout(t); ok(v); }, bad: (e) => { clearTimeout(t); bad(e); } });
      try {
        firstLink.send(encodeFrame({ op: 'forward', session, start_pos: pos, n, hidden: H, wire: 'f16', id: 0, route: chain.route,
                                     reply_id: rid, reply_to: me, last: chain.last, ...(chain.by_host ? { by_host: chain.by_host } : {}),
                                     ...(chain.reply_by_host ? { reply_by_host: true } : {}) }, new Uint8Array(toF16(X).buffer)));
      } catch (e) {                                  // 12-01: a closed link ("invalid state") fails this ask; the retry starts fresh
        clearTimeout(t); directWaits.delete(rid); this._dropPrivate();
        bad(Object.assign(new Error('the link to the first device closed'), { restart: true }));
      }
    });
    try {
      // 12-02 (live: a plan's answer started 16 s after it was asked, and the log couldn't say why):
      // how long the host took to say go, and how the link to the first device came to be ready
      const tBegin = performance.now(); let linkHow = 'none', tLink0 = 0, tLink1 = 0;
      link.send(JSON.stringify({ op: 'begin', id: beginId, session, direct: typeof RTCPeerConnection !== 'undefined' }));
      const g = await go;
      const goMs = performance.now() - tBegin;
      alive = setInterval(() => { try { link.send(JSON.stringify({ op: 'alive', session })); } catch (e) {} }, Math.min(30000, (this.pvIdleMs || 120000) / 4));
      let whyNot = g && g.nodirect ? String(g.nodirect).slice(0, 120) : '';
      if (g && g.chain) {
        chain = g.chain;
        // 11-29: one link to the first device for all of this page's questions (it keeps one per asker)
        tLink0 = performance.now();
        try {
          const cur = this._pvFirst;
          if (cur && cur.dev === chain.first) {
            linkHow = 'reused';
            firstLink = await cur.p;
            if (firstLink.readyState !== 'open') { this._pvFirst = null; throw new Error('closed'); }
          } else {
            linkHow = 'opened';
            const p = openTo(chain.first); this._pvFirst = { dev: chain.first, p };
            p.catch(() => { if (this._pvFirst && this._pvFirst.p === p) this._pvFirst = null; });
            firstLink = await p;
          }
        } catch (e) {
          linkHow += '+retried(' + String(e && e.message || e).slice(0, 40) + ')';
          // 12-02 (live: 4 Deep Brief parts started together, the first link attempt failed, one part
          // opened a new one and the other three went the host's way "still opening"): every part
          // waits for the one link being opened, once
          try {
            if (!this._pvFirst || this._pvFirst.dev !== chain.first) {
              const p = openTo(chain.first); this._pvFirst = { dev: chain.first, p };
              p.catch(() => { if (this._pvFirst && this._pvFirst.p === p) this._pvFirst = null; });
            }
            firstLink = await this._pvFirst.p;
            if (firstLink.readyState !== 'open') throw new Error('closed');
          } catch (e2) { firstLink = null; chain = null; whyNot = 'no link to the first device: ' + String(e2 && e2.message || e2).slice(0, 80); }
        }
        tLink1 = performance.now();
      }
      const step = async (pos, X, n) => {
        if (!firstLink) return fwd(pos, X, n);
        const out = await fwdDirect(pos, X, n);
        return out.subarray((n - 1) * H, n * H);
      };
      // 12-01 (Butch: Deep Brief "really slow" on the iPad; measure before deciding): where each
      // private answer's time goes - this device's own steps vs waiting on the crew
      const tm = { t0: Date.now(), edge: 0, crew: 0, open: 0 };
      const timed = async (k, f) => { const t = performance.now(); try { return await f(); } finally { tm[k] += performance.now() - t; } };
      const ids = tok.encode(chatPrompt(messages));
      const X = new Float32Array(ids.length * H);
      const tEmbed = performance.now();
      for (let r = 0; r < ids.length; r++) X.set(await timed('edge', () => edges.embed(ids[r])), r * H);   // a phone may fetch a rare word's row
      tm.embedOpen = performance.now() - tEmbed;
      // one frame if it fits a data channel message (~256 KB); longer prompts go in pieces
      const per = Math.max(1, Math.floor(200000 / (H * 4)));
      let out = null;
      const perDirect = Math.max(1, Math.floor((this.pieceBytes || 200000) / (H * 2)));     // f16 frames to the first device (tests: smaller)
      const rowsPer = firstLink ? perDirect : per;
      if (firstLink && ids.length > rowsPer && this.pipelinePieces !== false) {
        // 12-02 (live, iPad Deep Brief: each wave-2 part spent ~33 s reading a ~420-word prompt, piece
        // after piece, each waiting for the last to come all the way back): every piece goes out at
        // once, in order. Each device still runs them in order, but the next device works on piece 1
        // while this one does piece 2, and the trips overlap instead of adding up.
        const sends = [];
        for (let r = 0, i = 0; r < ids.length; r += rowsPer, i++) {
          const k = Math.min(rowsPer, ids.length - r);
          sends.push(fwdDirect(r, X.subarray(r * H, (r + k) * H), k, 30000 + i * 15000).then((o) => o.subarray((k - 1) * H, k * H)));
        }
        const tP = performance.now();
        const outs = await timed('crew', () => Promise.all(sends));
        out = outs[outs.length - 1];
        tm.pieces = { n: sends.length, s: +((performance.now() - tP) / 1000).toFixed(2), together: true };
      } else {
        const tP = performance.now(); let n = 0;
        for (let r = 0; r < ids.length; r += rowsPer, n++) {
          const k = Math.min(rowsPer, ids.length - r);
          out = await timed('crew', () => step(r, X.subarray(r * H, (r + k) * H), k));
        }
        tm.pieces = { n, s: +((performance.now() - tP) / 1000).toFixed(2), together: false };
      }
      tm.open = Date.now() - tm.t0;
      let next = await timed('edge', () => edges.next(out));
      const dec = tok.decoder();
      let text = '', n = 0, pos = ids.length;
      while (!edges.eos.has(next) && n < maxTokens) {
        n++; words = n;
        const w = dec(next); text += w; if (onText) onText(w, text);
        if (n === maxTokens) break;
        const x = await timed('edge', () => edges.embed(next));
        out = await timed('crew', () => step(pos, x, 1));
        pos += 1;
        next = await timed('edge', () => edges.next(out));
      }
      const st = edges.stats || {};
      // 12-02: this answer's share of the word-pick split (graphics chip / scan / exact check), ms a word
      const sp0 = this._pickSplit || (this._pickSplit = new WeakMap()), prev = sp0.get(edges) || { g: 0, s: 0, e: 0, p: 0, w: 0, r: 0, n: 0 };
      const now = { g: st.gpuMs || 0, s: st.scanMs || 0, e: st.exactMs || 0, p: st.picks || 0, w: st.gpuWorkMs || 0, r: st.gpuReadMs || 0, n: st.gpuPasses || 0 }; sp0.set(edges, now);
      const dp = Math.max(1, now.p - prev.p), dn = Math.max(1, now.n - prev.n);
      const pick = st.picks ? { pick_gpu_ms: Math.round((now.g - prev.g) / dp), pick_scan_ms: Math.round((now.s - prev.s) / dp), pick_exact_ms: Math.round((now.e - prev.e) / dp),
        // 12-02: of the graphics chip's time, its work vs getting the scores back; which shader
        ...(now.n > prev.n ? { gpu_work_ms: +((now.w - prev.w) / dn).toFixed(1), gpu_read_ms: +((now.r - prev.r) / dn).toFixed(1), gpu_wide: !!st.gpuWide } : {}) } : {};
      this.log({ event: 'private_timing', words: n, prompt_words: ids.length, secs: +((Date.now() - tm.t0) / 1000).toFixed(1), go_s: +(goMs / 1000).toFixed(1), link_s: +(((tLink1 || tLink0) - tLink0) / 1000).toFixed(1), link_how: linkHow, open_s: +(tm.open / 1000).toFixed(1), open_embed_s: +((tm.embedOpen || 0) / 1000).toFixed(1), ...(tm.pieces ? { prompt_pieces: tm.pieces.n, prompt_crew_s: tm.pieces.s, pieces_together: tm.pieces.together } : {}),
                 own_ms_word: Math.round(tm.edge / Math.max(1, n)), crew_ms_word: Math.round(tm.crew / Math.max(1, n)), direct: !!firstLink, ...(firstLink ? {} : { why_not_direct: whyNot || (g && !g.chain ? 'the host offered no chain' : '') }),
                 ...pick, rare_looked_up: st.rare || 0, rare_4bit: (st.approx || 0) + (st.approxIn || 0), phone: !!edges.phone });
      return text;
    } finally {
      clearInterval(alive);
      try { link.send(JSON.stringify({ op: 'end', session, words })); } catch (e) {}
      for (const pc of pcs) { try { pc.close(); } catch (e) {} }
      unlisten2(); unlisten1();
      try { link.removeEventListener && link.removeEventListener('close', onClose); } catch (e) {}
    }
  }

  _dropChat() { if (this.chatLink) { const l = this.chatLink; this.chatLink = null; l.then((x) => x.close(), () => {}); } this._dropPrivate(); }

  // 12-01 (live: after the host changed, the iPad's retry failed with "The object is in an invalid
  // state": it reused the old link to the first device): a retry opens every private link afresh
  _dropPrivate() {
    const first = this._pvFirst; this._pvFirst = null;
    if (first) first.p.then((dc) => { try { dc.close(); } catch (e) {} }, () => {});
    for (const pc of [...(this._pvFirstPcs || []), ...(this._pvReplyPcs || [])]) { try { pc.close(); } catch (e) {} }
    this._pvFirstPcs = []; this._pvReplyPcs = []; this._pvOffers = new Set();
    const waits = this._pvWaits; this._pvWaits = null; this._pvFrame = null;
    if (waits) for (const w of waits.values()) { try { w.bad(Object.assign(new Error('the link to the crew was reset'), { restart: true })); } catch (e) {} }
  }

  async chat(messages, { maxTokens = 400, onText, onRestart, onQueued, tries = 3 } = {}) {
    let soFar = '';                        // words of this answer already shown (private path)
    for (let attempt = 1; ; attempt++) {
      try {
        if (this.fleet && this.kit) return await this.queue.run(this.dev, 1, () => this._answer(messages, maxTokens, { onText, onRestart }), onQueued);
        if (!this.meet.host) throw new Error('no host right now');
        if (!this.chatLink) {
          const p = this.chatLink = this.meet.linkToHost(20000, 'chat');
          // 12-01: a link that closes (the host went, an outage) is forgotten, so the next ask opens a
          // fresh one; a link that stays open is kept through a lease renewal (same host)
          p.then((l) => l && l.addEventListener && l.addEventListener('close', () => { if (this.chatLink === p) this.chatLink = null; }), () => { if (this.chatLink === p) this.chatLink = null; });
        }
        let link = await this.chatLink;
        if (link && link.readyState !== undefined && link.readyState !== 'open' && link.readyState !== 1) {   // closed while kept
          this.chatLink = null; throw new Error('the link to the host closed');   // retried below (limited)
        }
        if (this.askKit && !this.wordsAsText) {
          // 11-29: a retry carries on from the words already written (the crew gets them as the
          // start of its reply) instead of starting the answer over
          const base = soFar;
          const msgs = base ? messages.slice(0, -1).concat([{ ...messages[messages.length - 1], content: (String(messages[messages.length - 1].content).includes(REPLY_START) ? String(messages[messages.length - 1].content) : String(messages[messages.length - 1].content) + REPLY_START) + base }]) : messages;
          let more;
          try {
            more = await this._askPrivate(link, msgs, Math.max(1, maxTokens - Math.round(base.length / 4)),
              { onText: (w, all) => { soFar = base + all; if (onText) onText(w, soFar); }, onQueued });
          } catch (e) {
            // 12-01: a phone that can't keep its words (the kit didn't fit) asks as text from now on,
            // and says so (the app shows why on the question)
            if (!e || !e.noKit) throw e;
            this.wordsAsText = String(e.message || 'this phone could not keep its words').slice(0, 100);
            this.askKitP = null;
            this.log({ event: 'words_as_text', why: this.wordsAsText });
            continue;
          }
          return base + more;
        }
        return await new Promise((ok, bad) => {
          const id = Math.random().toString(36).slice(2);
          let text = '';
          const off = this._listen(link, (ev) => {            // 11-29: one dispatcher (questions at once)
            let m; try { m = JSON.parse(ev.data); } catch (e) { return false; }
            if (m.id !== id) return false;
            if (m.op === 'text') { text += m.w; if (onText) onText(m.w, text); }
            else if (m.op === 'restart') { text = ''; if (onRestart) onRestart(); }
            else if (m.op === 'queued') { if (onQueued) onQueued(m.position); }
            else if (m.op === 'done') { off(); ok(text); }
            else if (m.op === 'error') { off(); bad(new Error(m.error)); }
            return true;
          });
          link.addEventListener('close', () => bad(new Error('the link to the host dropped')));
          link.send(JSON.stringify({ op: 'ask', id, messages, max_tokens: maxTokens }));
        });
      } catch (e) {
        this._dropChat();
        this.log({ event: 'chat_retry', attempt, error: String(e && e.message || e) });
        if (attempt >= tries) throw e;
        if (onRestart && !soFar) onRestart();
        await sleep(2000 * attempt);                         // a new host is being picked
      }
    }
  }

  stop() {
    this.stopped = true; this.gen++;
    clearInterval(this.rescore); clearInterval(this.refacts); clearInterval(this.statusTimer); clearTimeout(this.graceTimer);
    this._dropLink(); this._stopHosting();
    if (this.meet) this.meet.close();
  }
}
