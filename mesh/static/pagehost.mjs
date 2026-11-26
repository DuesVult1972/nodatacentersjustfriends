// The host role in the page (Decision #184, step 2): the coordinator any capable device
// runs. It turns words into token ids, sends rows through the chain's stages (other
// devices' layer slices, or its own), and picks each next word, exactly like the Python
// host (mesh/coordinator.py): the same edges at full precision (bfloat16 widened to
// float32 is exact), greedy decoding, the lowest token id on ties.
//
//   const edges = await loadEdges(base)            // /host/edges + meta
//   const co = new PageCoordinator(edges, stages)  // stages: [{forward(session, pos, X, n), reset(session)}]
//   const { ids, text } = await co.generateIds(promptIds, maxTokens, { onToken })
//
// Stages are anything with that interface: a local engine slice (localStage below) or a
// remote device (next step: frames over a WebRTC link found through the meeting point).

export async function loadEdges(base = '', fetchFn = fetch) {
  const meta = await (await fetchFn(base + '/host/edges/meta')).json();
  const buf = await (await fetchFn(base + '/host/edges')).arrayBuffer();
  const u16 = (off, n) => new Uint16Array(buf.slice(off, off + n));
  const embed = u16(...meta.embed);
  const head = meta.head ? u16(...meta.head) : embed;
  const norm = new Float32Array(buf.slice(meta.norm[0], meta.norm[0] + meta.norm[1]));
  return makeEdges({ ...meta, embed, head, norm });
}

export function makeEdges({ vocab, hidden: H, eps, embed, head, norm, eos, model }) {
  const bits = new Uint32Array(H), row = new Float32Array(bits.buffer);   // one bf16 row widened
  const widen = (u16, r) => {
    const base = r * H;
    for (let i = 0; i < H; i++) bits[i] = u16[base + i] << 16;
    return row;
  };
  return {
    vocab, hidden: H, model, eos: new Set(eos || []),
    embed(id) { return new Float32Array(widen(embed, id)); },
    // final norm + output layer + argmax (lowest id on ties, like torch.argmax)
    next(h) {
      let ss = 0;
      for (let i = 0; i < H; i++) ss += h[i] * h[i];
      const inv = 1 / Math.sqrt(ss / H + eps);
      const n = new Float32Array(H);
      for (let i = 0; i < H; i++) n[i] = h[i] * inv * norm[i];
      let best = -Infinity, arg = 0;
      for (let v = 0; v < vocab; v++) {
        const w = widen(head, v);
        let s = 0;
        for (let i = 0; i < H; i++) s += n[i] * w[i];
        if (s > best) { best = s; arg = v; }
      }
      return arg;
    },
  };
}

let nextSession = 0;

export class PageCoordinator {
  constructor(edges, stages) {
    this.edges = edges;
    this.stages = stages;
  }

  async run(session, pos, X, n) {
    for (const st of this.stages) X = await st.forward(session, pos, X, n);
    return X;
  }

  // prompt ids in, greedy words out; onToken(id) as each word is picked
  async generateIds(ids, maxTokens, { onToken, stop } = {}) {
    const H = this.edges.hidden;
    const session = `ph${Date.now().toString(36)}${(nextSession++).toString(36)}`;
    const X = new Float32Array(ids.length * H);
    ids.forEach((id, r) => X.set(this.edges.embed(id), r * H));
    try {
      let out = await this.run(session, 0, X, ids.length);
      let next = this.edges.next(out.subarray((ids.length - 1) * H, ids.length * H));
      const got = [];
      let pos = ids.length;
      while (!this.edges.eos.has(next) && got.length < maxTokens && !(stop && stop())) {
        got.push(next);
        if (onToken) onToken(next);
        if (got.length === maxTokens) break;
        out = await this.run(session, pos, this.edges.embed(next), 1);
        pos += 1;
        next = this.edges.next(out);
      }
      return { ids: got };
    } finally {
      for (const st of this.stages) { try { await st.reset(session); } catch (e) {} }
    }
  }
}

// A slice this device runs itself (any engine from the page code: WebGPU, WebGL, CPU)
export function localStage(engine) {
  const H = engine.stats().hidden;
  return {
    name: 'local', engine,
    async forward(session, pos, X, n) {
      engine.useSession(session);
      if (n > 1 && engine.forwardBatch) return engine.forwardBatch(X, n, pos);
      const out = new Float32Array(n * H);
      for (let r = 0; r < n; r++) out.set(await engine.forward(X.subarray(r * H, (r + 1) * H), pos + r), r * H);
      return out;
    },
    reset(session) { engine.reset(session); },
  };
}

// -- remote stages: another device's slice, driven with the frames devices already speak --
const te = new TextEncoder(), td = new TextDecoder();
export function encodeFrame(header, blob = new Uint8Array(0)) {
  const json = te.encode(JSON.stringify(header));
  const b = blob instanceof Uint8Array ? blob : new Uint8Array(blob.buffer || blob);
  const out = new Uint8Array(8 + json.length + b.length);
  const v = new DataView(out.buffer);
  v.setUint32(0, json.length); v.setUint32(4, b.length);
  out.set(json, 8); out.set(b, 8 + json.length);
  return out.buffer;
}
export function decodeFrame(buf) {
  const v = new DataView(buf);
  const jl = v.getUint32(0), bl = v.getUint32(4);
  return { header: JSON.parse(td.decode(new Uint8Array(buf, 8, jl))), blob: new Uint8Array(buf, 8 + jl, bl) };
}
// float16 on the wire, like the Python host (half the bytes per hop)
function toF16(f32) {
  const out = new Uint16Array(f32.length), fb = new Float32Array(1), ib = new Uint32Array(fb.buffer);
  for (let i = 0; i < f32.length; i++) {
    fb[0] = f32[i]; const x = ib[0];
    const sign = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 0xff) - 127 + 15; let m = x & 0x7fffff;
    if (e >= 31) { out[i] = sign | 0x7c00 | (((x >>> 23) & 0xff) === 0xff && m ? 0x200 : 0); continue; }
    if (e <= 0) {
      if (e < -10) { out[i] = sign; continue; }
      m |= 0x800000; const shift = 14 - e; let h = m >>> shift;
      const rem = m & ((1 << shift) - 1), half = 1 << (shift - 1);
      if (rem > half || (rem === half && (h & 1))) h++;
      out[i] = sign | h; continue;
    }
    let h = (e << 10) | (m >>> 13); const rem = m & 0x1fff;
    if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
    out[i] = sign | h;
  }
  return out;
}
function fromF16(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

export class RemoteStage {
  // link: WebSocket-shaped (send(ArrayBuffer), onmessage, readyState): a WebRTC channel
  constructor(link, name = 'device') {
    this.link = link; this.name = name; this.nextId = 1; this.waits = new Map();
    link.binaryType = 'arraybuffer';
    link.onmessage = (ev) => {
      if (typeof ev.data === 'string') return;
      const { header, blob } = decodeFrame(ev.data);
      if (header.op === 'progress') return;               // a long load: still alive
      const w = this.waits.get(header.id);
      if (!w) return;
      this.waits.delete(header.id);
      if (header.ok === false) w.reject(new Error(`${name}: ${header.error || 'failed'}`));
      else w.resolve({ header, blob: blob.slice() });
    };
  }
  call(header, blob, timeoutMs = 60000) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const t = setTimeout(() => { this.waits.delete(id); reject(new Error(`${this.name} did not answer ${header.op} in ${timeoutMs / 1000}s`)); }, timeoutMs);
      this.waits.set(id, { resolve: (r) => { clearTimeout(t); resolve(r); }, reject: (e) => { clearTimeout(t); reject(e); } });
      this.link.send(encodeFrame({ ...header, id }, blob));
    });
  }
  async load(model, start, end, maxCtx = 2048, extra = {}) {
    const { header } = await this.call({ op: 'hello', proto: 1, name: this.name, model, start, end, session: 'probe',
                                         warm: false, max_ctx: maxCtx, ...extra }, undefined, 3600e3);
    this.layers = [start, end];
    return header;
  }
  async forward(session, pos, X, n) {
    const H = X.length / n;
    const f16 = toF16(X);
    const { blob } = await this.call({ op: 'forward', session, start_pos: pos, n, hidden: H, wire: 'f16' },
                                     new Uint8Array(f16.buffer));
    return fromF16(new Uint16Array(blob.buffer, blob.byteOffset, blob.byteLength / 2));
  }
  async reset(session) { await this.call({ op: 'reset', session }, undefined, 15000); }
}

// Two WebSocket-shaped ends wired together (tests, and a device hosting itself)
export function linkPair(delayMs = 0) {
  const mk = () => ({ readyState: 1, binaryType: 'arraybuffer', onmessage: null, onopen: null, onclose: null, onerror: null,
                      listeners: { message: [], close: [] },
                      addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); },
                      close() { if (this.readyState !== 1) return; this.readyState = 3; this.peer.readyState = 3;
                                for (const s of [this, this.peer]) { if (s.onclose) s.onclose({}); for (const f of s.listeners.close) f({}); } } });
  const a = mk(), b = mk();
  a.peer = b; b.peer = a;
  const deliver = (to, data) => setTimeout(() => {
    if (to.readyState !== 1) return;
    const ev = { data: data instanceof ArrayBuffer ? data.slice(0) : data };
    if (to.onmessage) to.onmessage(ev);
    for (const f of to.listeners.message) f(ev);
  }, delayMs);
  a.send = (d) => deliver(b, d); b.send = (d) => deliver(a, d);
  setTimeout(() => { for (const s of [a, b]) if (s.onopen) s.onopen({}); }, 0);
  return [a, b];
}
