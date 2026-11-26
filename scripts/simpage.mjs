// One simulated worker page (see simdevice.mjs). Browser APIs the page code
// uses are replaced with Node equivalents; storage lives in files so it outlives
// a killed page, like a phone's.
import { parentPort, workerData } from 'node:worker_threads';
import { existsSync, readFileSync, writeFileSync, mkdirSync, readdirSync, unlinkSync, rmSync } from 'node:fs';

const { host, profile } = workerData;
const dir = profile.dir;
const post = (m) => parentPort.postMessage(m);

// --- browser shims ---------------------------------------------------------
globalThis.window = globalThis;
const lsFile = `${dir}/localStorage.json`;
const ls = existsSync(lsFile) ? JSON.parse(readFileSync(lsFile, 'utf8')) : {};
let probeLayerMb = 0;            // from the host's probe request (one layer, MB)
const saveLs = () => writeFileSync(lsFile, JSON.stringify(ls));
globalThis.localStorage = {
  getItem: (k) => (k in ls ? ls[k] : null),
  setItem: (k, v) => {
    ls[k] = String(v); saveLs();
    // 11-25: out of memory at the layer that doesn't fit, like a real phone (the old
    // 300 ms timer after load-start let pages die a layer early or late, so crash
    // reports were wrong and good phones were learned a layer too small)
    // 11-25: the memory test (spike) is killed the same way when it steps past this
    // device's memory: mem_layers layers' worth after the page's 80% planning share
    // spike_blind: the test passes but loads still die (seen 11-16: page memory, not
    // GPU memory, was the limit), so the host must learn from the crash
    if (k === 'qm_spike' && profile.mem_layers !== undefined && probeLayerMb && !profile.spike_blind) {
      const limit = (profile.mem_layers + 0.9) * probeLayerMb / 0.8;
      if (+v > limit) {
        post({ type: 'oom', spike_mb: +v });
        const end = Date.now() + 3600e3; while (Date.now() < end) { /* the tab is being killed */ }
      }
    }
    const m = k === 'qm_loading' && /:(\d+)-(\d+)@(\d+)$/.exec(String(v));
    if (m && profile.mem_layers !== undefined && +m[3] - +m[1] >= profile.mem_layers) {
      post({ type: 'oom', layers: +m[3] - +m[1] + 1 });
      const end = Date.now() + 3600e3; while (Date.now() < end) { /* the tab is being killed */ }
    }
  },
  removeItem: (k) => { delete ls[k]; saveLs(); },
};
const ss = {};
globalThis.sessionStorage = {
  getItem: (k) => (k in ss ? ss[k] : null), setItem: (k, v) => { ss[k] = String(v); },
  removeItem: (k) => { delete ss[k]; },
};
const cacheDir = `${dir}/cache`;
mkdirSync(cacheDir, { recursive: true });
const keyFile = (k) => `${cacheDir}/${Buffer.from(k).toString('base64url')}`;
const keyOf = (r) => (typeof r === 'string' ? r : new URL(r.url).pathname);
const cache = {
  async match(k) { const f = keyFile(keyOf(k)); return existsSync(f) ? new Response(readFileSync(f)) : undefined; },
  async put(k, resp) { writeFileSync(keyFile(keyOf(k)), new Uint8Array(await resp.arrayBuffer())); },
  async keys() { return readdirSync(cacheDir).map((f) => ({ url: 'http://sim' + Buffer.from(f, 'base64url').toString() })); },
  async delete(k) { const f = keyFile(keyOf(k)); if (existsSync(f)) { unlinkSync(f); return true; } return false; },
};
globalThis.caches = { open: async () => cache, delete: async () => { rmSync(cacheDir, { recursive: true, force: true }); mkdirSync(cacheDir, { recursive: true }); return true; } };
const url = new URL(`${host}/worker?token=nodatacentersjustfriends&name=${encodeURIComponent(profile.name || 'device')}`);
globalThis.location = { search: url.search, protocol: url.protocol, host: url.host, href: url.href,
                        reload: () => post({ type: 'reload' }) };
Object.defineProperty(globalThis, 'navigator', { value: { userAgent: profile.ua, maxTouchPoints: profile.touch || 0 },
                                                   configurable: true });
// Real WebRTC between simulated devices (seeding). node-datachannel crashes inside
// worker threads, so the real connections live in simdevice.mjs's main thread and
// this page gets a thin stand-in with the browser's API (only what the page uses).
{
  let nextId = 0, nextRid = 0;
  const waits = new Map(), pcs = new Map(), dcs = new Map();
  const rpc = (op, args, transfer) => new Promise((resolve, reject) => {
    const rid = ++nextRid; waits.set(rid, { resolve, reject });
    parentPort.postMessage({ type: 'rtc', op, rid, ...args }, transfer || []);
  });
  globalThis.__rtcReply = (m) => {
    if (m.rid) { const w = waits.get(m.rid); waits.delete(m.rid); if (w) (m.error ? w.reject(new Error(m.error)) : w.resolve(m.result)); return; }
    if (m.ev === 'datachannel') { const pc = pcs.get(m.pc); const dc = new SimDC(m.dc, m.label); if (pc && pc.ondatachannel) pc.ondatachannel({ channel: dc }); return; }
    const dc = dcs.get(m.dc); if (!dc) return;
    if (m.ev === 'open') { dc.readyState = 'open'; if (dc.onopen) dc.onopen(); }
    else if (m.ev === 'close') { dc.readyState = 'closed'; if (dc.onclose) dc.onclose(); }
    else if (m.ev === 'message') { if (dc.onmessage) dc.onmessage({ data: m.data }); }
    else if (m.ev === 'buffered') dc.bufferedAmount = m.amount;
  };
  class SimDC {
    constructor(id, label) { this.id = id; this.label = label || ''; this.readyState = 'connecting'; this.bufferedAmount = 0; this.binaryType = 'arraybuffer'; dcs.set(id, this); }
    send(d) {
      if (typeof d === 'string') { parentPort.postMessage({ type: 'rtc', op: 'send', dc: this.id, data: d }); return; }
      let b = new Uint8Array(d.buffer ? d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) : d);
      if (profile.corrupt_seed) { b = new Uint8Array(b); for (let i = 0; i < b.length; i += 7) b[i] ^= 0x5a; }
      this.bufferedAmount += b.length;
      parentPort.postMessage({ type: 'rtc', op: 'send', dc: this.id, data: b.buffer }, [b.buffer]);
    }
    close() { parentPort.postMessage({ type: 'rtc', op: 'dcclose', dc: this.id }); }
  }
  globalThis.RTCPeerConnection = class SimPC {
    constructor(cfg) { this.id = ++nextId; pcs.set(this.id, this); this.iceGatheringState = 'new'; this.localDescription = null;
                       parentPort.postMessage({ type: 'rtc', op: 'new', pc: this.id, cfg: cfg || {} }); }
    createDataChannel(label, opts) { const id = `${process.pid}-${this.id}-${++nextId}`; const dc = new SimDC(id, label);
                                     parentPort.postMessage({ type: 'rtc', op: 'dc', pc: this.id, dc: id, label, opts: opts || {} }); return dc; }
    async createOffer() { return { type: 'offer', sdp: await rpc('offer', { pc: this.id }) }; }      // gathered already
    async createAnswer() { return { type: 'answer', sdp: await rpc('answer', { pc: this.id }) }; }
    async setLocalDescription(d) { this.localDescription = d; this.iceGatheringState = 'complete'; }
    async setRemoteDescription(d) { await rpc('remote', { pc: this.id, desc: { type: d.type, sdp: d.sdp } }); }
    addEventListener() {}
    close() { parentPort.postMessage({ type: 'rtc', op: 'close', pc: this.id }); }
  };
}
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), host), o);

// --- fault injection on the socket ------------------------------------------
const dec = new TextDecoder(), enc = new TextEncoder();
const parse = (buf) => {
  const v = new DataView(buf); const jl = v.getUint32(0); const bl = v.getUint32(4);
  return { header: JSON.parse(dec.decode(new Uint8Array(buf, 8, jl))), blob: new Uint8Array(buf, 8 + jl, bl) };
};
const build = (header, blob) => {
  const j = enc.encode(JSON.stringify(header)); const out = new Uint8Array(8 + j.length + blob.length);
  const v = new DataView(out.buffer); v.setUint32(0, j.length); v.setUint32(4, blob.length);
  out.set(j, 8); out.set(blob, 8 + j.length); return out.buffer;
};
let sock = null, layers = 0, deaf = false;
const RealWS = globalThis.WebSocket;
globalThis.WebSocket = class SimSocket extends RealWS {
  constructor(u) {
    super(u);
    sock = this;
    deaf = false;            // a new connection is a fresh one
    this.addEventListener('message', (ev) => {
      try {
        const { header } = parse(ev.data);
        if (header.op === 'probe' && header.layer_mb) probeLayerMb = header.layer_mb;
        if (header.op === 'hello' && header.start !== undefined) {
          layers = header.end - header.start;
          post({ type: 'load-start', layers });
        }
      } catch (e) { /* not ours */ }
    });
  }
  // a connection that silently stops delivering (half-open): the page's
  // handler never sees another frame and no error ever fires
  set onmessage(fn) { super.onmessage = (ev) => { if (!deaf) fn(ev); }; }
  // 11-25: listeners added with addEventListener (the page's watchdog uses one)
  // must go deaf too, or the watchdog keeps hearing frames and never fires
  addEventListener(type, fn, opts) {
    if (type !== 'message') return super.addEventListener(type, fn, opts);
    return super.addEventListener(type, (ev) => { if (!deaf) fn(ev); }, opts);
  }
  get onmessage() { return super.onmessage; }
  send(data) {
    try {
      const { header, blob } = parse(data);
      if (header.op === 'probe' && header.ok && profile.probe) {
        return super.send(build({ ...header, ...profile.probe }, blob));
      }
      if (header.op === 'hello' && header.ok && profile.slow_load_s && header.start !== undefined) {
        // a slow device's load: the reply comes slow_load_s later, with download
        // progress frames meanwhile (bytes moving = alive), like a phone on slow Wi-Fi
        let got = 0; const total = 1e9;
        const tick = setInterval(() => { got += 1e7; try { super.send(build({ op: 'progress', got, total }, new Uint8Array(0))); } catch (e) {} }, 2000);
        setTimeout(() => { clearInterval(tick); post({ type: 'loaded', layers }); try { super.send(data); } catch (e) {} },
                   profile.slow_load_s * 1000);
        return;
      }
      if (header.op === 'hello' && header.ok) post({ type: 'loaded', layers });
      // a device whose math is wrong (bad driver, broken kernel, or dishonest):
      // its activations come back as garbage (11-25, DEVICE_RULES gap 3)
      if ((header.op === 'forward' || header.op === 'check') && header.ok !== false && profile.corrupt && blob.length) {
        const bad = new Uint8Array(blob);
        for (let i = 0; i < bad.length; i += 3) bad[i] ^= 0x5a;
        return super.send(build(header, bad));
      }
      if (header.op === 'forward' && profile.slow_ms) {
        const wait = profile.slow_ms * layers * (header.n || 1);
        setTimeout(() => { try { super.send(data); } catch (e) {} }, wait);
        return;
      }
    } catch (e) { /* send as is */ }
    return super.send(data);
  }
};
parentPort.on('message', (m) => {
  if (m.type === 'rtc-r') { globalThis.__rtcReply(m); return; }
  if (m.type === 'drop' && sock) sock.close();
  if (m.type === 'deaf') deaf = true;
  if (m.type === 'freeze') { const end = Date.now() + 3600e3; while (Date.now() < end) { /* frozen page */ } }
});

// --- run the real page code -------------------------------------------------
const src = await (await realFetch(new URL('/shader.js', host))).text();
const file = `${dir}/shader_${process.pid}_${Date.now()}.mjs`;
writeFileSync(file, src);
const { startWorkerPage } = await import(file);
unlinkSync(file);
startWorkerPage({ say: (t) => post({ type: 'log', text: String(t) }), reload: () => post({ type: 'reload' }) });
