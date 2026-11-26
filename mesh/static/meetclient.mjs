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

export class MeetClient {
  constructor({ url, dev, code = '', name = '', score = 0, owner = '', ice = [], onHost, onLink, onChat, onPeer, say, WebSocketImpl }) {
    Object.assign(this, { url, dev, code, name, ice, onHost, onLink, onChat, onPeer });
    this.say = say || (() => {});
    this._score = score; this.owner = owner;
    this.host = null; this.epoch = 0; this.answers = new Map(); this.closed = false;
    const q = new URLSearchParams({ dev, code, name });
    if (owner) q.set('owner', owner);
    const WS = WebSocketImpl || WebSocket;
    this.ws = new WS(`${url}${url.includes('?') ? '&' : '?'}${q}`);
    this.ready = new Promise((ok, bad) => { this.ws.onopen = ok; this.ws.onerror = bad; });
    this.ws.onmessage = (e) => this._on(JSON.parse(e.data));
    this.ws.onclose = () => { this.closed = true; clearInterval(this.renewTimer); };
    this.ready.then(() => { if (this._score) this._send({ op: 'candidate', score: this._score }); });
    // renew well inside the lease (a third of it; the meeting point says how long in 'renewed')
    this.ttlMs = 15000;
    const renew = () => {
      if (this.host === this.dev && this.ws.readyState === 1) this._send({ op: 'renew', epoch: this.epoch });
    };
    this.renewTimer = setInterval(renew, 1000);
    this._renewEvery = () => { clearInterval(this.renewTimer); this.renewTimer = setInterval(renew, Math.max(500, Math.min(4000, this.ttlMs / 3))); };
  }
  set score(s) { this._score = s; if (this.ws.readyState === 1) this._send({ op: 'candidate', score: s }); }
  get score() { return this._score; }
  get isHost() { return this.host === this.dev; }
  _send(m) { try { this.ws.send(JSON.stringify(m)); } catch (e) {} }

  _on(m) {
    if (m.op === 'welcome' || m.op === 'host' || m.op === 'not_host') {
      const h = m.op === 'host' ? (m.dev ? { dev: m.dev, epoch: m.epoch } : null) : m.host;
      const was = this.host;
      this.host = h ? h.dev : null; this.epoch = h ? h.epoch : (m.epoch || this.epoch);
      if (was !== this.host || m.op === 'host') {
        this.say(this.host ? (this.isHost ? 'this device is the host now' : `host: ${this.host}`) : 'no host right now');
        if (this.onHost) this.onHost({ dev: this.host, epoch: this.epoch, me: this.isHost, why: m.why });
      }
    } else if (m.op === 'renewed') {
      if (m.ttl_ms && m.ttl_ms !== this.ttlMs) { this.ttlMs = m.ttl_ms; this._renewEvery(); }
    } else if (m.op === 'rtc') {
      if (m.kind === 'answer') { const w = this.answers.get(m.sid); if (w) w(m.sdp); }
      else if (m.kind === 'offer') this._accept(m).catch((e) => this.say('link from ' + m.from + ' failed: ' + e.message));
    } else if (m.op === 'peer') {
      if (this.onPeer) this.onPeer(m);
    } else if (m.op === 'reload') {
      // the site has newer code: this page reloads itself (no setup on anyone's machine)
      this.say('newer code on the site: reloading');
      if (this.onReload) this.onReload(m); else if (globalThis.location && globalThis.location.reload) setTimeout(() => globalThis.location.reload(), 500);
    } else if (m.op === 'handover') {
      if (this.onHandover) this.onHandover(m); else this.release();
    }
  }

  release() { this._send({ op: 'release', epoch: this.epoch }); }
  caps(c) { this._send({ op: 'caps', caps: c }); }

  // a device (purpose 'host') or a person asking (purpose 'chat'): open a link to the host
  async linkToHost(timeoutMs = 20000, purpose = 'host') {
    if (!this.host || this.isHost) throw new Error('no host to link to');
    const to = this.host;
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

  close() { this.closed = true; clearInterval(this.renewTimer); try { this.ws.close(); } catch (e) {} }
}

// How capable this device is of hosting (Butch 11-26: "that device taking over as host if
// deemed faster/more capable"). The meeting point moves the lease to a candidate whose
// score beats the host's by 25% for 3 minutes (Butch's machines count double until launch).
// 0 = can't host. What the host role needs:
//   - a graphics chip (WebGPU) with room for the output layer + its own working memory
//     (the 30B's output layer is 622 MB in bfloat16; the 235B's about the same)
//   - a steady link to everyone: low round trip to the meeting point, and upload
//   - staying put: plugged in, online a while (a phone on battery is a poor host)
//   - speed for its own last layers + word picking (ms per layer from its probe)
export function hostScore({ webgpu = false, memoryMb = 0, needMb = 1200, msPerLayer = 50, rttMs = 100,
                            uploadMbps = 5, plugged = true, onlineMin = 0, mobile = false } = {}) {
  if (!webgpu || memoryMb < needMb || mobile) return 0;
  const room = Math.min(memoryMb / needMb, 4);              // more memory: more of its own layers, more answers at once
  const speed = Math.min(20 / Math.max(msPerLayer, 0.5), 10); // 2 ms/layer -> 10, 20 ms/layer -> 1
  const link = Math.min(uploadMbps / 10, 3) * (100 / (100 + rttMs));
  const steady = (plugged ? 1 : 0.3) * Math.min(1, 0.3 + onlineMin / 15);
  return Math.round(100 * room * speed * link * steady) / 100;
}
