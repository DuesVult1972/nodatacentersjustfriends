import { originFor, crewSlug, CREW_ID, stale } from './models.js';
// The directory (11-27, checklist "Scaling": many crews per model, users spread across them).
// One small Durable Object that knows every crew and decides:
//   - which crew a contributing device joins: the crew still forming (not yet enough memory
//     to hold the model with headroom); when every crew is full, a new crew starts
//   - which crew a visitor's questions go to: the ready crew with the least load
//   - merges: a crew that can't hold its model for a while gives its devices to another
// Each crew is its own meeting point (a Meet object named after the crew), unchanged: one
// host lease, its devices, its chat. The first crew is "net" (pages from before crews).
//
// It never sees prompts or answers. Crews report every few seconds: their devices (id, role,
// tested memory), whether the host's crew is ready, and how busy it is.
//
//   GET  /crew?dev&role=device|visitor&mem=<MB>&prev=<crew>&model=   -> {crew, model, why}
//   POST /report {crew, model, devices:[{dev, role, mem}], host:{dev, ready, inFlight}|null}
//        -> {moves:[{dev, crew}]}
//   GET  /crews  -> the whole picture (for the network view and tests)
//   GET  /stats?dev  -> what this device has helped do {words, layer_words, since, last}
//   reports may carry work:{dev:{words,layer_words}} and served (words answered), counted by the host

const DIR_DEFAULTS = {
  FILL: 1.25,                // a crew is full at the model's memory x this (headroom for drops)
  STALE_MS: 120000,          // a crew that stopped reporting is gone (11-28: reports every 30 s now)
  PENDING_MS: 60000,         // a device sent to a crew counts there until the crew reports it
  SHORT_MS: 600000,          // a crew short of memory this long is merged into another
  MODEL_TTL_MS: 3600000,     // how long the model description is kept before asking again
};

// a made-up name from a device's random id (the page uses the same rule): nothing identifying
const FOX_ADJ = ['Swift', 'Quiet', 'Clever', 'Brave', 'Sunny', 'Misty', 'Rusty', 'Lucky', 'Nimble', 'Cozy', 'Bold', 'Merry'];
export function foxName(dev) {
  let h = 0; for (const ch of String(dev)) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `${FOX_ADJ[h % FOX_ADJ.length]} Fox ${1000 + (h >>> 8) % 9000}`;
}

export class Directory {
  constructor(ctx, env) {
    this.ctx = ctx;
    this.env = env;
    this.cfg = Object.fromEntries(Object.entries(DIR_DEFAULTS).map(([k, v]) => [k, Number(env[k] ?? v)]));
    this.crews = new Map();        // crew -> {crew, model, devices, host, at, shortSince}
    this.pending = new Map();      // dev -> {crew, mem, at}
    this.moves = new Map();        // crew -> [{dev, crew}]
    this.models = new Map();       // model id -> {need_mb, at}
    this.seq = 1;
    this.servedBy = new Map();     // crew -> words answered since this object started
    this.total = 0;                // words answered by every crew, ever (stored)
    this.ready = ctx.blockConcurrencyWhile(async () => {
      this.seq = (await ctx.storage.get('seq')) || 1;
      this.total = (await ctx.storage.get('total')) || 0;
      // 11-28 (live: every device flipped to "warming up"): crews are saved, so a directory that
      // Cloudflare put to sleep between requests wakes up still knowing them
      const saved = await ctx.storage.list({ prefix: 'crew:' });
      for (const [, c] of saved) if (c && c.crew) this.crews.set(c.crew, c);
    });
  }

  async fetch(req) {
    if (stale(req, this.env)) this.ctx.abort('stale code: restarting on the new version');   // 11-27, see index.js stamp
    await this.ready;
    const url = new URL(req.url);
    const now = Date.now();
    this.prune(now);
    if (url.pathname === '/report' && req.method === 'POST') {
      const r = await req.json().catch(() => null);
      if (!r || !CREW_ID.test(r.crew || '') || /^p_/.test(r.crew)) return Response.json({ error: 'bad report' }, { status: 400 });
      const old = this.crews.get(r.crew) || {};
      const devices = (Array.isArray(r.devices) ? r.devices : []).slice(0, 2000)
        .map((d) => ({ dev: String(d.dev || '').slice(0, 40), role: d.role === 'device' ? 'device' : 'visitor', mem: Math.max(0, Math.min(1e6, +d.mem || 0)), tier: tierOf(d.tier) }));
      const c = { crew: r.crew, model: String(r.model || 'default').slice(0, 80), devices, at: now,
                  host: r.host && typeof r.host === 'object' ? { dev: String(r.host.dev || ''), ready: !!r.host.ready, inFlight: +r.host.inFlight || 0,
                                                                   phase: String(r.host.phase || '').slice(0, 120) } : null,
                  gear: r.host && Array.isArray(r.host.gear) ? r.host.gear.slice(0, 40) : [],
                  shortSince: old.shortSince || 0, since: old.since || now };
      for (const d of devices) { const p = this.pending.get(d.dev); if (p && p.crew === r.crew) this.pending.delete(d.dev); }
      this.crews.set(r.crew, c);
      await this.ctx.storage.put('crew:' + r.crew, c);
      const need = await this.needMb(c.model);
      const short = this.memOf(c) < need;
      c.shortSince = short ? (c.shortSince || now) : 0;
      this.consolidate(c.model, need, now);
      await this.credit(r, c, now);
      const moves = this.moves.get(r.crew) || [];
      this.moves.delete(r.crew);
      return Response.json({ moves });
    }
    if (url.pathname === '/crew') {
      const dev = (url.searchParams.get('dev') || '').slice(0, 40);
      if (!/^[A-Za-z0-9_-]{4,40}$/.test(dev)) return Response.json({ error: 'bad device id' }, { status: 400 });
      const role = url.searchParams.get('role') === 'device' ? 'device' : 'visitor';
      const mem = Math.max(0, Math.min(1e6, +url.searchParams.get('mem') || 0));
      const prev = url.searchParams.get('prev') || '';
      const model = (url.searchParams.get('model') || 'default').slice(0, 80);
      const tier = tierOf(url.searchParams.get('tier'));
      const phone = url.searchParams.get('phone') === '1';   // 12-01: phones and tablets help, never start crews
      // 11-29 (Butch: reward people for bringing friends): a device that contributes for the first
      // time with a friend's invite link counts once for that friend
      const ref = (url.searchParams.get('ref') || '').slice(0, 40);
      if (role === 'device' && /^[A-Za-z0-9_-]{4,40}$/.test(ref) && ref !== dev && !(await this.ctx.storage.get('ref:' + dev))) {
        await this.ctx.storage.put('ref:' + dev, { by: ref, at: now });
        await this.ctx.storage.put('refs:' + ref, ((await this.ctx.storage.get('refs:' + ref)) || 0) + 1);
      }
      const out = role === 'device' ? await this.placeDevice(dev, mem, prev, model, now, tier, phone) : this.placeVisitor(dev, prev, model);
      return Response.json(out);
    }
    // 11-27: what each page is doing (its last events), so a stuck device can be diagnosed
    // without access to it. Kept in memory for 15 minutes; never stored.
    if (url.pathname === '/diag' && req.method === 'POST') {
      const r = await req.json().catch(() => null);
      if (r && /^[A-Za-z0-9_-]{4,40}$/.test(r.dev || '')) {
        // 11-28: saved (the directory sleeps between posts and woke up with nothing)
        await this.ctx.storage.put('diag:' + r.dev, { at: now, name: String(r.name || '').slice(0, 40), state: r.state || {}, events: (Array.isArray(r.events) ? r.events : []).slice(-40), timing: (Array.isArray(r.timing) ? r.timing : []).slice(-30) });
      }
      return Response.json({ ok: true });
    }
    if (url.pathname === '/diag') {
      const pages = {};
      for (const [k, v] of await this.ctx.storage.list({ prefix: 'diag:' })) {
        if (now - v.at > 900000) { this.ctx.storage.delete(k).catch(() => {}); continue; }
        pages[k.slice(5)] = v;
      }
      return Response.json({ pages });
    }
    if (url.pathname === '/stats') {
      const dev = (url.searchParams.get('dev') || '').slice(0, 40);
      if (!/^[A-Za-z0-9_-]{4,40}$/.test(dev)) return Response.json({ error: 'bad device id' }, { status: 400 });
      const t = (await this.ctx.storage.get('w:' + dev)) || { words: 0, layer_words: 0, since: null, last: null };
      const friends = (await this.ctx.storage.get('refs:' + dev)) || 0;
      const nick = (await this.ctx.storage.get('nick:' + dev)) || '';
      return Response.json({ dev, ...t, friends, nick, network_words: this.total });
    }
    // 11-29 (Butch: achievements, a leaderboard for most contribution, rewards for bringing friends)
    if (url.pathname === '/profile' && req.method === 'POST') {
      const r = await req.json().catch(() => null);
      const dev = String((r && r.dev) || '').slice(0, 40);
      if (!/^[A-Za-z0-9_-]{4,40}$/.test(dev)) return Response.json({ error: 'bad device id' }, { status: 400 });
      const nick = String((r && r.nick) || '').replace(/<[^>]*>/g, ' ').replace(/[^\p{L}\p{N} ._'-]/gu, '').replace(/\s+/g, ' ').trim().slice(0, 24);
      if (nick) await this.ctx.storage.put('nick:' + dev, nick); else await this.ctx.storage.delete('nick:' + dev);
      return Response.json({ ok: true, nick });
    }
    if (url.pathname === '/leaderboard') {
      // everyone who helped, ranked by the words they helped the crew write (counted by the hosts,
      // never by the devices); friends brought shown beside it. Nicknames only.
      const rows = [];
      for (const [k, v] of await this.ctx.storage.list({ prefix: 'w:', limit: 5000 })) {
        if (v && v.words > 0) rows.push({ dev: k.slice(2), words: v.words, layer_words: v.layer_words || 0 });
      }
      rows.sort((a, b) => b.words - a.words || b.layer_words - a.layer_words);
      const top = rows.slice(0, 20);
      const nicks = await this.ctx.storage.get(top.map((r) => 'nick:' + r.dev));
      const refs = await this.ctx.storage.get(top.map((r) => 'refs:' + r.dev));
      const me = (url.searchParams.get('dev') || '').slice(0, 40);
      const rank = me ? rows.findIndex((r) => r.dev === me) + 1 : 0;
      return Response.json({ people: rows.length, top: top.map((r, i) => ({ rank: i + 1, nick: nicks.get('nick:' + r.dev) || foxName(r.dev), words: r.words,
        friends: refs.get('refs:' + r.dev) || 0, you: r.dev === me })), your_rank: rank || null },
        { headers: { 'Cache-Control': 'no-store' } });
    }
    if (url.pathname === '/crews') {
      const list = [];
      for (const c of this.crews.values()) {
        list.push({ crew: c.crew, model: c.model, devices: c.devices.filter((d) => d.role === 'device').length,
                    visitors: c.devices.filter((d) => d.role === 'visitor').length, mem_mb: this.memOf(c),
                    need_mb: await this.needMb(c.model), tier: this.tierOfCrew(c) || null, host: c.host, short_since: c.shortSince || null,
                    words_served: this.servedBy.get(c.crew) || 0, gear: c.gear || [] });
      }
      list.sort((a, b) => crewNo(a.crew) - crewNo(b.crew));
      return Response.json({ crews: list, network_words: this.total, at: now });
    }
    return new Response('not found', { status: 404 });
  }

  // contribution credit (11-27): words each device helped write, as counted by the crew's host.
  // Kept in storage per device (survives restarts); the crew keeps a running count too.
  async credit(r, c, now) {
    const served = Math.max(0, Math.min(1e5, +r.served || 0));
    c.served = (this.servedBy.get(c.crew) || 0) + served;
    this.servedBy.set(c.crew, c.served);
    const work = r.work && typeof r.work === 'object' ? Object.entries(r.work).slice(0, 500) : [];
    if (!work.length && !served) return;
    const puts = {};
    for (const [dev, w] of work) {
      if (!/^[A-Za-z0-9_-]{4,40}$/.test(dev) || !w) continue;
      const k = 'w:' + dev;
      const t = (await this.ctx.storage.get(k)) || { words: 0, layer_words: 0, since: now };
      t.words += Math.max(0, Math.min(1e5, +w.words || 0));
      t.layer_words += Math.max(0, Math.min(1e7, +w.layer_words || 0));
      t.last = now;
      puts[k] = t;
    }
    this.total = (this.total || 0) + served;
    puts.total = this.total;
    await this.ctx.storage.put(puts);
  }

  // a crew's speed: what most of its devices are (reported or on their way); '' = unknown
  tierOfCrew(c) {
    const n = { fast: 0, slow: 0 };
    for (const d of c.devices || []) if (d.role === 'device' && n[d.tier] !== undefined) n[d.tier]++;
    for (const t of c.tiers || []) if (n[t] !== undefined) n[t]++;
    for (const [dev, p] of this.pending) if (p.crew === c.crew && n[p.tier] !== undefined && !(c.devices || []).some((d) => d.dev === dev) && !c.tiers) n[p.tier]++;
    return n.fast > n.slow ? 'fast' : n.slow > n.fast ? 'slow' : n.fast ? 'fast' : '';
  }

  prune(now) {
    for (const [k, c] of this.crews) if (now - c.at > this.cfg.STALE_MS) { this.crews.delete(k); this.ctx.storage.delete('crew:' + k).catch(() => {}); }
    for (const [k, p] of this.pending) if (now - p.at > this.cfg.PENDING_MS) this.pending.delete(k);
  }

  // memory a crew has (devices it reported + devices sent its way that haven't arrived yet)
  memOf(c) {
    let m = 0;
    const seen = new Set();
    for (const d of c.devices) if (d.role === 'device') { m += d.mem; seen.add(d.dev); }
    for (const [dev, p] of this.pending) if (p.crew === c.crew && !seen.has(dev)) m += p.mem;
    return m;
  }

  // the model's memory need: from the files origin's model description (layers x layer size)
  async needMb(model) {
    if (this.env.NEED_MB) return Number(this.env.NEED_MB);
    const k = model || 'default';
    const got = this.models.get(k);
    if (got && Date.now() - got.at < this.cfg.MODEL_TTL_MS) return got.need_mb;
    let need = got ? got.need_mb : 16000;
    try {
      const origin = originFor(this.env, k);
      if (origin) {
        const r = await fetch(new URL('/host/model', origin), { headers: this.env.FILES_TOKEN ? { 'X-NDC-Token': this.env.FILES_TOKEN } : {} });
        const m = await r.json();
        if (m.layers > 0 && m.layer_bytes > 0) need = Math.ceil(m.layers * m.layer_bytes / 1e6);
      }
    } catch (e) {}
    this.models.set(k, { need_mb: need, at: Date.now() });
    return need;
  }

  // crews of a model, including ones just started that haven't reported yet (devices sent
  // there are pending: without them every device in a burst lands in the first crew)
  crewsOf(model) {
    const list = [...this.crews.values()].filter((c) => c.model === model || model === 'default' || c.model === 'default');
    for (const p of this.pending.values()) {
      if (!list.some((c) => c.crew === p.crew)) list.push({ crew: p.crew, model, devices: [], host: null, at: p.at, shortSince: 0, forming: true });
      const v = list.find((c) => c.crew === p.crew);
      if (v && v.forming) (v.tiers = v.tiers || []).push(p.tier || '');
    }
    return list;
  }

  async placeDevice(dev, mem, prev, model, now, tier = '', phone = false) {
    const need = await this.needMb(model);
    const full = need * this.cfg.FILL;
    const crews = this.crewsOf(model);
    // sent somewhere a moment ago (a merge, a burst of joins): that decision stands
    const sent = this.pending.get(dev);
    if (sent) return { crew: sent.crew, model, why: 'already sent to this crew' };
    const here = crews.find((c) => c.devices.some((d) => d.dev === dev));
    // stays where it is (or was): its crew knows it, its layers may be loaded there
    // 11-28 (live: an iPhone sat alone in an old empty crew, "warming up", while the others had
    // a crew): staying put only counts if the crew is more than this device, or answers
    const isReady = (c) => !!(c.host && c.host.ready);
    if (here) {
      const alone = here.devices.filter((d) => d.dev !== dev).length === 0 && !isReady(here);
      const better = crews.find((c) => c !== here && (isReady(c) || c.devices.length > 0));
      if (!(alone && better)) return { crew: here.crew, model, why: 'already in this crew' };
      here.devices = here.devices.filter((d) => d.dev !== dev);
    }
    const back = crews.find((c) => c.crew === prev && (c.devices.some((d) => d.dev !== dev) || isReady(c)));
    if (back && this.memOf(back) < full * 1.5) return this.send(dev, mem, back, model, now, 'back to its crew', tier);
    const slug = crewSlug(model);
    const ours = (id) => id === slug || id.startsWith(slug + '-');
    if (!crews.length) return this.send(dev, mem, { crew: prev && CREW_ID.test(prev) && ours(prev) ? prev : slug }, model, now, 'first crew', tier);
    // a device that carries no layers (a phone: seeds files, checks math) helps the crew that
    // answers, the biggest one; it never starts a crew of its own (11-27: phones did)
    // 11-29 (live: an iPhone offering 512 MB started its own "slow" crew, net-7, alone forever): a
    // device that can't hold an eighth of the model is a helper too, never a crew of its own
    // 12-01 (live: an iPhone offering 4 GB was sent to an empty crew, alone): a phone or tablet
    // (its memory test is capped low and its browser may drop it any time) is always a helper
    if (mem <= 0 || mem < need / 8 || phone) {
      const best = crews.slice().sort((a, b) => (b.host && b.host.ready ? 1 : 0) - (a.host && a.host.ready ? 1 : 0) || this.memOf(b) - this.memOf(a))[0];
      return this.send(dev, mem > 0 ? mem : 0, best, model, now, 'helps a crew (passing files, checking math)', tier);
    }
    // 11-27 (live: two half crews, neither able to load): while no crew answers yet, every device
    // joins the biggest crew, whatever the memory figures say (they are rough: a device's tested
    // memory is more than the layers it really holds). New crews only start once one runs.
    const anyReady = crews.some((c) => c.host && c.host.ready);
    if (!anyReady && crews.length) {
      const biggest = crews.slice().sort((a, b) => this.memOf(b) - this.memOf(a) || crewNo(a.crew) - crewNo(b.crew))[0];
      return this.send(dev, mem, biggest, model, now, 'no crew answers yet: everyone pools together', tier);
    }
    // the forming crew closest to running first (fewest devices short of the model). Speed
    // pools (11-27): a crew of its own speed first (fast with fast, slow with slow), but never
    // waiting for one: with few devices everyone pools together
    // 12-01 (live: an iPhone pressing Contribute was moved out of the crew that answers into an
    // empty leftover crew, alone, with no host to ask): an empty crew isn't forming
    const forming = crews.filter((c) => this.memOf(c) < full && this.memOf(c) > 0).sort((a, b) => this.memOf(b) - this.memOf(a));
    // and while a crew answers, a device that holds under a quarter of the model (a phone) helps
    // that crew instead of starting one it would sit in alone (speed pools still form from
    // devices that hold a real share)
    const answering = crews.filter((c) => c.host && c.host.ready).sort((a, b) => this.memOf(b) - this.memOf(a));
    if (answering.length && !forming.length && mem < need / 4) return this.send(dev, mem, answering[0], model, now, 'helps the crew that answers (too small to start one)', tier);
    const mine = tier ? forming.filter((c) => { const t = this.tierOfCrew(c); return !t || t === tier; }) : [];
    if (mine.length) return this.send(dev, mem, mine[0], model, now, `joins the ${tier} crew that is forming`, tier);
    // no crew of its speed is forming: while nothing answers yet, everyone pools together; once
    // the network runs, it starts a crew of its own speed (a crew still short after SHORT_MS
    // merges into another, whatever its speed)
    const running = crews.some((c) => c.host && c.host.ready);
    if (forming.length && !(tier && running)) return this.send(dev, mem, forming[0], model, now, 'joins the crew that is forming', tier);
    // every crew is full (or none of its speed is forming): start another copy of the model
    let id;
    do { this.seq += 1; id = `${slug}-${this.seq}`; } while (this.crews.has(id));
    await this.ctx.storage.put('seq', this.seq);
    return this.send(dev, mem, { crew: id }, model, now, forming.length ? `a new ${tier} crew starts` : 'every crew is full: a new crew starts', tier);
  }

  send(dev, mem, c, model, now, why, tier = '') {
    this.pending.set(dev, { crew: c.crew, mem, at: now, tier });
    return { crew: c.crew, model, why };
  }

  placeVisitor(dev, prev, model) {
    const crews = this.crewsOf(model);
    const here = crews.find((c) => c.devices.some((d) => d.dev === dev));
    const load = (c) => (c.host ? c.host.inFlight : 0) + c.devices.filter((d) => d.role === 'visitor').length;
    const ready = crews.filter((c) => c.host && c.host.ready).sort((a, b) => load(a) - load(b));
    if (here && here.host && here.host.ready && (!ready.length || load(here) <= load(ready[0]) + 2)) return { crew: here.crew, model, why: 'already here' };
    // 11-29 (Butch: "fast contributors get faster crews"): someone only asking goes to a ready crew
    // that isn't a fast one when there is one; fast crews stay for the fast devices carrying them
    const notFast = ready.filter((c) => this.tierOfCrew(c) !== 'fast');
    if (notFast.length) return { crew: notFast[0].crew, model, why: 'least busy ready crew (fast crews kept for fast contributors)' };
    if (ready.length) return { crew: ready[0].crew, model, why: 'least busy ready crew' };
    if (crews.length) return { crew: crews.sort((a, b) => this.memOf(b) - this.memOf(a))[0].crew, model, why: 'no crew ready yet: the closest' };
    return { crew: crewSlug(model), model, why: 'first crew' };
  }

  // a crew short of memory for SHORT_MS hands its devices to the crew closest to running
  // (two half crews become one working crew); the receiving crew is never the short one
  consolidate(model, need, now) {
    const crews = this.crewsOf(model);
    if (crews.length < 2) return;
    // nothing answers anywhere: fold every other crew into the biggest one after a minute
    if (!crews.some((c) => c.host && c.host.ready)) {
      const to = crews.slice().sort((a, b) => this.memOf(b) - this.memOf(a) || crewNo(a.crew) - crewNo(b.crew))[0];
      for (const c of crews) {
        if (c === to || c.forming || this.moves.has(c.crew) || now - (c.since || (c.since = now)) < 60000) continue;
        const moves = c.devices.filter((d) => d.role === 'device').map((d) => ({ dev: d.dev, crew: to.crew }));
        if (!moves.length) continue;
        this.moves.set(c.crew, moves);
        for (const m of moves) this.pending.set(m.dev, { crew: to.crew, mem: (c.devices.find((d) => d.dev === m.dev) || {}).mem || 0, at: now });
      }
      return;
    }
    for (const c of crews) {
      if (c.forming || !c.shortSince || now - c.shortSince < this.cfg.SHORT_MS || this.moves.has(c.crew)) continue;
      const others = crews.filter((o) => o !== c && !this.moves.has(o.crew));
      if (!others.length) continue;
      // into the biggest other crew (a ready one if any): the merge must not shrink a working one
      const to = others.sort((a, b) => this.memOf(b) - this.memOf(a))[0];
      if (this.memOf(to) < this.memOf(c)) continue;     // the bigger side receives
      const moves = c.devices.filter((d) => d.role === 'device').map((d) => ({ dev: d.dev, crew: to.crew }));
      if (!moves.length) continue;
      this.moves.set(c.crew, moves);
      for (const m of moves) this.pending.set(m.dev, { crew: to.crew, mem: (c.devices.find((d) => d.dev === m.dev) || {}).mem || 0, at: now });
      c.shortSince = 0;
    }
  }
}

const tierOf = (t) => (t === 'fast' || t === 'slow' ? t : '');
const crewNo = (id) => (/-\d+$/.test(id) ? +id.split('-').pop() : 1);
