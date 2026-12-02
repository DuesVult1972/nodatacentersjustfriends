// A page's side of the meeting point (Decision #184): one WebSocket to /meet for finding
// each other and the host lease; everything else goes device to device over WebRTC.
//
//   const m = new MeetClient({ url, dev, code, name, score, owner, ice, onHost, onLink, say })
//   m.score = 42            // I can host (0 = I can't); re-sent when it changes
//   await m.linkToHost()    // a device: a WebSocket-shaped link to the current host
//   onLink(link, from)      // the host: a device opened its link (drive it with RemoteStage)
//   onChat(link, from)      // the host: a page opened a chat link (JSON asks, streamed words back)
//   onHost({dev, epoch, me}) // the lease moved (me = this page now hosts)
//
// The host renews its lease every few seconds; a not_host reply means it lost the lease
// (it stops serving at once: devices only follow the epoch the meeting point announced).

export function dcLink(dc, pc) {
  // RTCDataChannel -> the WebSocket shape the device page and RemoteStage expect
  const link = {
    binaryType: 'arraybuffer', onmessage: null, onopen: null, onclose: null, onerror: null,
    listeners: { message: [], close: [] },
    get readyState() { return dc.readyState === 'open' ? 1 : dc.readyState === 'connecting' ? 0 : 3; },
    get bufferedAmount() { return dc.bufferedAmount; },
    send(d) { dc.send(d); },
    close() { try { dc.close(); } catch (e) {} try { pc && pc.close(); } catch (e) {} },
    addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); },
  };
  dc.binaryType = 'arraybuffer';
  dc.onmessage = (ev) => { if (link.onmessage) link.onmessage(ev); for (const f of link.listeners.message) f(ev); };
  dc.onopen = () => { if (link.onopen) link.onopen({}); };
  let closed = false;
  const shut = () => { if (closed) return; closed = true; if (link.onclose) link.onclose({}); for (const f of link.listeners.close) f({}); };
  dc.onclose = shut;
  dc.onerror = (e) => { if (link.onerror) link.onerror(e); };
  if (pc) pc.onconnectionstatechange = () => { if (['failed', 'closed', 'disconnected'].includes(pc.connectionState)) shut(); };
  return link;
}

const gathered = (pc, ms = 3000) => new Promise((r) => {
  if (pc.iceGatheringState === 'complete') return r();
  const t = setTimeout(r, ms);
  pc.onicegatheringstatechange = () => { if (pc.iceGatheringState === 'complete') { clearTimeout(t); r(); } };
});

// 11-27: the meeting-point socket in a dedicated worker. Worker timers keep running while the
// page's main thread is busy (a host loading layers stalled 10+ s and lost its lease every
// 15 s) and aren't cut to once a minute in a hidden tab. The worker renews the lease itself
// while the page says it is alive (a beat at least every 90 s); a page that is truly stuck
// stops beating and loses the lease, as it should.
// a model's first crew (meet/src/models.js crewSlug, same rule): net for the main model
export function crewSlug(m) {
  if (!m || m === 'default') return 'net';
  return 'm_' + String(m).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 28);
}

// binary frames as text for relayed links (the meeting point's socket carries JSON)
function toB64(d) {
  const u = d instanceof Uint8Array ? d : d instanceof ArrayBuffer ? new Uint8Array(d) : new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
  let s = '';
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000));
  return btoa(s);
}
function fromB64(t) {
  const bin = atob(t), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u.buffer;
}

export const SOCKET_WORKER = `
let ws = null, timer = null, beat = Date.now(), want = null;
const stop = () => { clearInterval(timer); timer = null; };
onmessage = (e) => {
  const m = e.data;
  if (m.t === 'open') {
    ws = new WebSocket(m.url);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => postMessage({ t: 'open' });
    ws.onerror = () => postMessage({ t: 'error' });
    ws.onclose = (ev) => { stop(); postMessage({ t: 'close', code: ev.code, reason: ev.reason }); };
    ws.onmessage = (ev) => postMessage({ t: 'msg', data: ev.data });
  } else if (m.t === 'send') { try { ws.send(m.data); } catch (err) {} }
  else if (m.t === 'close') { stop(); try { ws.close(); } catch (err) {} }
  else if (m.t === 'beat') beat = Date.now();
  else if (m.t === 'renew') {
    const w = m.want;
    if (JSON.stringify(w) === JSON.stringify(want)) return;
    want = w; stop();
    if (w) timer = setInterval(() => {
      if (Date.now() - beat > 90000) return;
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ op: 'renew', epoch: w.epoch }));
    }, w.every);
  }
};`;

function workerSocket(url) {
  if (typeof Worker === 'undefined' || typeof Blob === 'undefined' || typeof URL.createObjectURL !== 'function') return new WebSocket(url);
  let w;
  try { w = new Worker(URL.createObjectURL(new Blob([SOCKET_WORKER], { type: 'text/javascript' }))); }
  catch (e) { return new WebSocket(url); }
  const s = {
    readyState: 0, onopen: null, onclose: null, onerror: null, onmessage: null,
    send(d) { w.postMessage({ t: 'send', data: d }); },
    close() { w.postMessage({ t: 'close' }); },
    beat() { w.postMessage({ t: 'beat' }); },
    renew(want) { w.postMessage({ t: 'renew', want }); },
  };
  w.onmessage = (e) => {
    const m = e.data;
    if (m.t === 'open') { s.readyState = 1; if (s.onopen) s.onopen({}); }
    else if (m.t === 'msg') { if (s.onmessage) s.onmessage({ data: m.data }); }
    else if (m.t === 'error') { if (s.onerror) s.onerror({}); }
    else if (m.t === 'close') { s.readyState = 3; w.terminate(); if (s.onclose) s.onclose({ code: m.code, reason: m.reason }); }
  };
  w.postMessage({ t: 'open', url });
  return s;
}

export class MeetClient {
  constructor({ url, dev, code = '', name = '', score = 0, owner = '', ice = [], onHost, onLink, onChat, onPeer, say, WebSocketImpl,
                retryMs = 1000, retryMaxMs = 30000, crew = '', role = '', mem = 0, tier = '', model = '' }) {
    Object.assign(this, { url, dev, code, name, ice, onHost, onLink, onChat, onPeer, retryMs, retryMaxMs, crew, role, mem, tier, model });
    this.say = say || (() => {});
    this._score = score; this.owner = owner;
    this.host = null; this.epoch = 0; this.answers = new Map(); this.closed = false;
    this.relays = new Map(); this.relayOk = new Map();   // links relayed through the meeting point
    this.relayOnly = !!globalThis.NDC_RELAY_ONLY;        // tests: as if no direct link could open
    this.WS = WebSocketImpl || null;
    this.tries = 0;
    let first;
    this.ready = new Promise((ok) => { first = ok; });
    this._first = first;
    this.ttlMs = 15000;
    this._connect();
    // renew well inside the lease (a third of it; the meeting point says how long in 'renewed').
    // 11-27: in a browser the socket lives in a small background worker that renews by itself,
    // so the host page's own heavy work (loading layers) can't make its lease lapse; this
    // timer only tells the worker the page is still alive and what to renew
    const renew = () => {
      const want = this.host === this.dev ? { epoch: this.epoch, every: Math.max(500, Math.min(4000, this.ttlMs / 3)) } : null;
      if (this.ws && this.ws.renew) { this.ws.beat(); this.ws.renew(want); return; }
      if (want && this.ws && this.ws.readyState === 1) this._send({ op: 'renew', epoch: this.epoch });
    };
    this._renew = renew;
    this.renewTimer = setInterval(renew, 1000);
    this._renewEvery = () => { clearInterval(this.renewTimer); this.renewTimer = setInterval(renew, Math.max(500, Math.min(4000, this.ttlMs / 3))); };
  }

  // 11-27: the socket comes back by itself. A Worker deploy closes every page's socket; a page
  // that never reconnected could not be told to reload (the 11-26 takeover test). Same device
  // id again, so the meeting point sees the same page; one that is on old code is told to
  // reload as it rejoins. Closed with 4000 = this device opened a newer tab: that one wins.
  _connect() {
    const q = new URLSearchParams({ dev: this.dev, code: this.code, name: this.name });
    if (this.owner) q.set('owner', this.owner);
    if (this.crew) q.set('crew', this.crew);
    if (this.role) { q.set('role', this.role); q.set('mem', String(Math.round(this.mem || 0))); }
    if (this.tier) q.set('tier', this.tier);
    if (this.model && this.model !== 'default') q.set('model', this.model);
    const full = `${this.url}${this.url.includes('?') ? '&' : '?'}${q}`;
    const ws = this.WS ? new this.WS(full) : workerSocket(full);
    try { ws.binaryType = 'arraybuffer'; } catch (e) {}
    this.ws = ws;
    ws.onopen = () => {
      if (ws !== this.ws) return;
      this.tries = 0;
      this._first();
      if (this._score) this._send({ op: 'candidate', score: this._score });
      if (this.onReconnect && this.everOpen) this.onReconnect();
      this.everOpen = true;
    };
    ws.onerror = () => {};
    ws.onmessage = (e) => {
      if (ws !== this.ws) return;
      // 12-02: relayed binary messages come as raw bytes (were base64 inside JSON: a third bigger, parsed twice)
      if (typeof e.data !== 'string') {
        if (e.data && typeof e.data.arrayBuffer === 'function' && !(e.data instanceof ArrayBuffer)) e.data.arrayBuffer().then((b) => this._onBin(b));
        else this._onBin(e.data instanceof ArrayBuffer ? e.data : e.data.buffer.slice(e.data.byteOffset, e.data.byteOffset + e.data.byteLength));
        return;
      }
      this._on(JSON.parse(e.data));
    };
    ws.onclose = (e) => {
      for (const l of [...this.relays.values()]) l._shut();     // relayed links ride on this socket
      if (ws !== this.ws || this.closed) return;
      if (e && e.code === 4000) { this.closed = true; clearInterval(this.renewTimer); this.say('this device opened the site in another tab'); return; }
      const wait = Math.min(this.retryMaxMs, this.retryMs * 2 ** Math.min(this.tries++, 6)) * (0.75 + Math.random() * 0.5);
      this.say(`lost the meeting point; trying again in ${Math.round(wait / 1000)} s`);
      clearTimeout(this.retryTimer);
      this.retryTimer = setTimeout(() => { if (!this.closed) this._connect(); }, wait);
    };
  }
  set score(s) { this._score = s; if (this.ws && this.ws.readyState === 1) this._send({ op: 'candidate', score: s }); }
  get score() { return this._score; }
  get isHost() { return this.host === this.dev; }
  _send(m) { try { this.ws.send(JSON.stringify(m)); } catch (e) {} }
  // 12-02 binary relay: [to length][to][sid length][sid][bytes] out; the meeting point swaps
  // the address for the sender's ([from length][from][sid length][sid][bytes]) on the way in
  _sendBin(to, sid, d) {
    const enc = new TextEncoder(), t = enc.encode(to), s = enc.encode(sid);
    const body = d instanceof ArrayBuffer ? new Uint8Array(d) : new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
    const out = new Uint8Array(2 + t.length + s.length + body.length);
    out[0] = t.length; out.set(t, 1); out[1 + t.length] = s.length; out.set(s, 2 + t.length); out.set(body, 2 + t.length + s.length);
    this.ws.send(out.buffer);
  }
  _onBin(buf) {
    const b = new Uint8Array(buf); if (b.length < 3) return;
    const n = b[0], sn = b[1 + n]; if (2 + n + sn > b.length) return;
    const sid = new TextDecoder().decode(b.subarray(2 + n, 2 + n + sn));
    const link = this.relays.get(sid);
    if (link) link._recv({ raw: buf.slice(2 + n + sn) });
  }

  _on(m) {
    if (m.op === 'welcome') this.binRelay = !!m.bin_relay;      // 12-02: the meeting point passes raw bytes on
    if (m.op === 'welcome' || m.op === 'host' || m.op === 'not_host') {
      const h = m.op === 'host' ? (m.dev ? { dev: m.dev, epoch: m.epoch } : null) : m.host;
      const was = this.host;
      this.host = h ? h.dev : null; this.epoch = h ? h.epoch : (m.epoch || this.epoch);
      // the worker learns at once (a new host starts loading straight away and may not get
      // back to its timer before the lease runs out)
      if (this._renew) this._renew();
      if (was !== this.host || m.op === 'host') {
        this.say(this.host ? (this.isHost ? 'this device is the host now' : `host: ${this.host}`) : 'no host right now');
        if (this.onHost) this.onHost({ dev: this.host, epoch: this.epoch, me: this.isHost, why: m.why });
      }
    } else if (m.op === 'renewed') {
      if (m.ttl_ms && m.ttl_ms !== this.ttlMs) { this.ttlMs = m.ttl_ms; this._renewEvery(); this._renew(); }
    } else if (m.op === 'rtc') {
      if (m.kind === 'answer') { const w = this.answers.get(m.sid); if (w) w(m.sdp); }
      else if (m.kind === 'offer') this._accept(m).catch((e) => this.say('link from ' + m.from + ' failed: ' + e.message));
    } else if (m.op === 'relay') {
      const l = this.relays.get(m.sid); if (l) l._recv(m);
    } else if (m.op === 'relay_ok') {
      const w = this.relayOk.get(m.sid); if (w) w();
    } else if (m.op === 'relay_open') {
      if (!this.isHost || !['host', 'chat'].includes(m.purpose)) return;
      const link = this._relayLink(m.from, m.sid);
      this._send({ op: 'relay_ok', to: m.from, sid: m.sid });
      const f = m.purpose === 'chat' ? this.onChat : this.onLink; if (f) f(link, m.from);
    } else if (m.op === 'peer') {
      if (this.onPeer) this.onPeer(m);
    } else if (m.op === 'reload') {
      // the site has newer code: this page reloads itself (no setup on anyone's machine).
      // 11-27 (Butch: "sick of reloading tabs"): once per new version, not once per 10 minutes
      // (a manual reload used to block the next deploy's reload). A page that reloaded for a
      // version and still got old code (a cache) doesn't loop: it stays until the next version.
      if (this.onReload) return this.onReload(m);
      let last = '', at = 0;
      try { last = sessionStorage.getItem('ndc_reloaded_for') || ''; at = +sessionStorage.getItem('ndc_reloaded') || 0; } catch (e) {}
      const target = m.code || 'unknown';
      // 12-01 (live: the PC reloaded the moment a deploy landed, got the old page from an edge
      // that hadn't updated yet, then stayed on old code and the crew never got the fix): a page
      // still on old code after reloading tries again a minute later, up to 3 times per version
      let tries = 0; try { tries = last === target ? +sessionStorage.getItem('ndc_reload_tries') || 1 : 0; } catch (e) {}
      if (tries >= 3) { this.say('newer code on the site (reloaded 3 times for it; staying)'); return; }
      if (this._reloadTimer) return;
      const wait = tries ? Math.max(500, at + 60000 - Date.now()) : Math.max(500, at + 20000 - Date.now());
      this.say(tries ? `newer code on the site: reloading again in ${Math.round(wait / 1000)} s (the last reload got old code)` : 'newer code on the site: reloading');
      this._reloadTimer = setTimeout(() => {
        try { sessionStorage.setItem('ndc_reloaded_for', target); sessionStorage.setItem('ndc_reloaded', String(Date.now())); sessionStorage.setItem('ndc_reload_tries', String(tries + 1)); } catch (e) {}
        if (globalThis.location && globalThis.location.reload) globalThis.location.reload();
      }, wait);
    } else if (m.op === 'move') {
      // 11-27 (crews): the directory merges this crew into another; the page rejoins there
      if (this.onMove) this.onMove(m);
    } else if (m.op === 'handover') {
      if (this.onHandover) this.onHandover(m); else this.release();
    } else if (m.op === 'bans') {
      if (this.onBans) this.onBans(m.bans || {});
    }
  }

  release() { this._send({ op: 'release', epoch: this.epoch }); }
  ban(dev, ms) { this._send({ op: 'ban', dev, ms }); }
  caps(c) { this._send({ op: 'caps', caps: c }); }
  status(s) { this._send({ op: 'status', ...s }); }
  setRole(role, mem, tier = this.tier) { this.role = role; this.mem = mem; this.tier = tier; this._send({ op: 'role', role, mem, tier }); }

  // 11-27 (live: a PC and an iPhone could never open a direct link to a Mac host; some home
  // networks block it): a link relayed through the meeting point, as messages on the socket
  // both pages already have. Same shape as a direct link; slower, but it always connects.
  _relayLink(to, sid) {
    const self = this;
    const link = { readyState: 1, binaryType: 'arraybuffer', onmessage: null, onopen: null, onclose: null, onerror: null,
      listeners: { message: [], close: [] }, relay: true,
      addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); },
      removeEventListener(t, f) { const l = this.listeners[t]; if (l) { const i = l.indexOf(f); if (i >= 0) l.splice(i, 1); } },
      send(d) {
        if (link.readyState !== 1) throw new Error('relay closed');
        const bin = typeof d !== 'string';
        if (bin && self.binRelay && self.ws && self.ws.readyState === 1) return self._sendBin(to, sid, d);
        self._send({ op: 'relay', to, sid, b: bin ? 1 : 0, d: bin ? toB64(d) : d });
      },
      close() { if (link.readyState !== 1) return; self._send({ op: 'relay', to, sid, close: 1 }); shut(); } };
    const shut = () => {
      if (link.readyState === 3) return;
      link.readyState = 3; self.relays.delete(sid);
      if (link.onclose) link.onclose({}); for (const f of link.listeners.close) f({});
    };
    link._recv = (m) => {
      if (m.close) return shut();
      const ev = { data: m.raw ? m.raw : m.b ? fromB64(m.d) : m.d };
      if (link.onmessage) link.onmessage(ev); for (const f of link.listeners.message) f(ev);
    };
    link._shut = shut;
    this.relays.set(sid, link);
    return link;
  }

  async _relayToHost(to, purpose, timeoutMs) {
    const sid = `r${this.dev}-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 5)}`;
    const link = this._relayLink(to, sid);
    await new Promise((ok, bad) => {
      const t = setTimeout(() => { this.relayOk.delete(sid); link._shut(); bad(new Error('the host did not accept a relayed link')); }, timeoutMs);
      this.relayOk.set(sid, () => { clearTimeout(t); this.relayOk.delete(sid); ok(); });
      this._send({ op: 'relay_open', to, sid, purpose });
    });
    link.host = to; link.epoch = this.epoch;
    this.say(`linked to the host through the meeting point (a direct link couldn't open)`);
    return link;
  }

  // a device (purpose 'host') or a person asking (purpose 'chat'): open a link to the host,
  // direct if the networks allow it, else relayed through the meeting point
  async linkToHost(timeoutMs = 20000, purpose = 'host') {
    if (!this.host || this.isHost) throw new Error('no host to link to');
    const to = this.host;
    if (this.relayOnly || this.direct === false) return this._relayToHost(to, purpose, timeoutMs);
    try { return await this._linkDirect(to, Math.min(timeoutMs, this.directMs || 10000), purpose); }
    catch (e) {
      if (!this.host || this.host !== to) throw e;
      this.direct = this.directFails = (this.directFails || 0) + 1 >= 2 ? false : this.direct;   // twice failed: relay from now on
      return this._relayToHost(to, purpose, timeoutMs);
    }
  }

  async _linkDirect(to, timeoutMs, purpose) {
    const pc = new RTCPeerConnection({ iceServers: this.ice });
    const dc = pc.createDataChannel(purpose, { ordered: true });
    const link = dcLink(dc, pc);
    await pc.setLocalDescription(await pc.createOffer());
    await gathered(pc);
    const sid = `${this.dev}-${Date.now().toString(36)}`;
    const answer = new Promise((ok, bad) => {
      const t = setTimeout(() => { this.answers.delete(sid); bad(new Error('the host did not answer the link')); }, timeoutMs);
      this.answers.set(sid, (sdp) => { clearTimeout(t); this.answers.delete(sid); ok(sdp); });
    });
    this._send({ op: 'rtc', to, kind: 'offer', sid, sdp: pc.localDescription.sdp, purpose });
    await pc.setRemoteDescription({ type: 'answer', sdp: await answer });
    await new Promise((ok, bad) => {
      if (dc.readyState === 'open') return ok();
      const t = setTimeout(() => bad(new Error('the link to the host never opened')), timeoutMs);
      const prev = link.onopen;
      link.onopen = (e) => { clearTimeout(t); link.onopen = prev; ok(e); };
    });
    link.host = to; link.epoch = this.epoch;
    return link;
  }

  // the host: a device's offer -> answer; the channel becomes a link to drive
  async _accept(m) {
    if (!this.isHost || !['host', 'chat'].includes(m.purpose)) return;
    const pc = new RTCPeerConnection({ iceServers: this.ice });
    pc.ondatachannel = (ev) => {
      const link = dcLink(ev.channel, pc);
      const go = () => { const f = m.purpose === 'chat' ? this.onChat : this.onLink; if (f) f(link, m.from); };
      if (ev.channel.readyState === 'open') go(); else link.onopen = go;
    };
    await pc.setRemoteDescription({ type: 'offer', sdp: m.sdp });
    await pc.setLocalDescription(await pc.createAnswer());
    await gathered(pc);
    this._send({ op: 'rtc', to: m.from, kind: 'answer', sid: m.sid, sdp: pc.localDescription.sdp });
  }

  close() { this.closed = true; clearInterval(this.renewTimer); clearTimeout(this.retryTimer); try { this.ws.close(); } catch (e) {} }
}

// How suited this device is to host. 0 = can't host. What the host role needs:
//   - a graphics chip (WebGPU) with room for the output layer + its own working memory
//   - a steady link to everyone (low round trip, upload) and staying put (plugged in, online a while)
// 12-01 (Butch: "make sure super fast devices dont get stuck hosting.. would hate for a 5090 to be
// designated host"; "any device can be host, my macbook shouldnt have any special code"): the host
// only coordinates (the crew's layers are on devices), so among devices that can host, the one whose
// layers are worth LEAST to the crew hosts: more memory and a faster chip mean it should carry
// layers instead. The meeting point moves the lease to a candidate whose score beats the host's by
// 25% for 3 minutes; every device is scored the same way.
export function hostScore({ webgpu = false, memoryMb = 0, needMb = 1200, msPerLayer = 50, rttMs = 100,
                            uploadMbps = 5, plugged = true, onlineMin = 0, mobile = false } = {}) {
  if (!webgpu || memoryMb < needMb || mobile) return 0;
  const room = Math.min(memoryMb / needMb, 32);                 // how many layers' worth it could carry
  const speed = Math.min(20 / Math.max(msPerLayer, 0.25), 80);  // how fast it would run them
  const worth = room * speed;                                   // its value as a layer carrier
  const link = Math.min(uploadMbps / 10, 3) * (100 / (100 + rttMs));
  const steady = (plugged ? 1 : 0.3) * Math.min(1, 0.3 + onlineMin / 15);
  // steeper than 1/worth so similar devices still separate past the meeting point's 25% margin
  return Math.round(1e6 * link * steady / Math.pow(10 + worth, 1.5)) / 100;
}
