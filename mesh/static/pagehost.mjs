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

// 11-26: the edges straight from Hugging Face (mesh/hubrecipe.py edges_recipe): input table
// and output layer are the public file's bytes, the final norm is widened; written straight
// into one buffer and checked against the SHA-256 in the recipe. Null = no public copy.
export async function hubEdges(model, base = '', fetchFn = fetch, onProgress = null) {
  const r = await fetchFn(`${base}/hub/${encodeURIComponent(model)}/edges.json`);
  if (!r.ok) return null;
  const rec = await r.json();
  const size = rec.parts.reduce((a, [, s, e, op]) => a + (op === 1 ? (e - s) * 2 : e - s), 0);
  const out = new Uint8Array(size);
  let pos = 0, got = 0;
  for (const [fi, s, e, op] of rec.parts) {
    const url = `https://huggingface.co/${rec.repo}/resolve/${rec.rev}/${rec.files[fi]}`;
    const resp = await fetch(url, { headers: { Range: `bytes=${s}-${e - 1}` }, referrerPolicy: 'no-referrer' });
    if (resp.status !== 206) throw new Error('Hugging Face: HTTP ' + resp.status);
    const tmp = op === 1 ? new Uint8Array(e - s) : null;
    let at = 0;
    const rd = resp.body.getReader();
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      if (at + value.byteLength > e - s) throw new Error('Hugging Face sent more than asked');
      (tmp || out).set(value, tmp ? at : pos + at);
      at += value.byteLength; got += value.byteLength;
      if (onProgress) onProgress(got, size);
    }
    if (at !== e - s) throw new Error('Hugging Face download short');
    if (tmp) {                         // bf16 -> f32
      const dv = new DataView(tmp.buffer), o = new Uint32Array(out.buffer, pos, tmp.length / 2);
      for (let k = 0; k < o.length; k++) o[k] = dv.getUint16(2 * k, true) << 16;
      pos += tmp.length * 2;
    } else pos += e - s;
  }
  if (rec.sha256) {
    const h = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', out))).map((b) => b.toString(16).padStart(2, '0')).join('');
    if (h !== rec.sha256) throw new Error('edges from Hugging Face failed the checksum');
  }
  return { meta: rec.meta, buf: out.buffer };
}

export async function loadEdges(base = '', fetchFn = fetch, device = null, { model = null, onProgress = null } = {}) {
  let meta = null, buf = null;
  if (model) {
    try { const h = await hubEdges(model, base, fetchFn, onProgress); if (h) ({ meta, buf } = h); } catch (e) { meta = null; }
  }
  if (!buf) {                          // the host's copy (fallback)
    meta = await (await fetchFn(base + '/host/edges/meta')).json();
    buf = await (await fetchFn(base + '/host/edges')).arrayBuffer();
  }
  // views, not copies: the edges are ~1.2 GB for the 30B
  const u16 = (off, n) => new Uint16Array(buf, off, n / 2);
  const embed = u16(...meta.embed);
  const head = meta.head ? u16(...meta.head) : embed;
  const norm = new Float32Array(buf, meta.norm[0], meta.norm[1] / 4);
  const parts = { ...meta, embed, head, norm };
  if (device) {                        // the graphics chip when there is room, else plain JS
    try { return await makeGpuEdges(device, parts); } catch (e) { /* falls back */ }
  }
  return makeEdges(parts);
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
      let next = await this.edges.next(out.subarray((ids.length - 1) * H, ids.length * H));
      const got = [];
      let pos = ids.length;
      while (!this.edges.eos.has(next) && got.length < maxTokens && !(stop && stop())) {
        got.push(next);
        if (onToken) onToken(next);
        if (got.length === maxTokens) break;
        out = await this.run(session, pos, this.edges.embed(next), 1);
        pos += 1;
        next = await this.edges.next(out);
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
export function toF16(f32) {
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
export function fromF16(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

let frameIds = 1;      // unique across every device link: a chain's reply can come back on any of them

export class RemoteStage {
  // link: WebSocket-shaped (send(ArrayBuffer), onmessage, readyState): a WebRTC channel
  constructor(link, name = 'device', onOther = null) {
    this.link = link; this.name = name; this.waits = new Map(); this.onOther = onOther;
    link.binaryType = 'arraybuffer';
    this.lastHeard = Date.now();
    link.onmessage = (ev) => {
      if (typeof ev.data === 'string') return;
      this.lastHeard = Date.now();
      const { header, blob } = decodeFrame(ev.data);
      if (header.op === 'progress') return;               // a long load: still alive
      if (header.op === 'rtc') { if (this.onOther) this.onOther(header, blob); return; }   // a link to another device
      const w = this.waits.get(header.id);
      if (!w) { if (header.op === 'forward' && header.ok === false && this.onOther) this.onOther(header, blob); return; }   // an asker's step failed
      this.waits.delete(header.id);
      if (header.ok === false) w.reject(new Error(`${name}: ${header.error || 'failed'}`));
      else w.resolve({ header, blob: blob.slice() });
    };
  }
  call(header, blob, timeoutMs = 60000) {
    const id = frameIds++;
    if (this.link.readyState !== undefined && this.link.readyState !== 1) {
      return Promise.reject(new Error(`${this.name}: link closed`));
    }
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

// -- chain mode (11-25 on the Python host, 11-27 here): a word goes host -> device 1 ->
// device 2 -> ... -> host over WebRTC links between the devices, instead of host -> device ->
// host for every device: half the internet legs. Prompt chunks (more rows than a WebRTC
// message holds) go the star way. The reply comes from the last device, or an error from
// whichever device failed, so the wait sits on every member's link.
// 11-27 (Butch: "we should only have one way"): the chain is the only way. A prompt bigger than
// one WebRTC message (~256 KB) goes down the chain in pieces, in order, each continuing the
// conversation where the last stopped (positions advance), so answers stay the same.
export const CHAIN_FRAME_BYTES = { max: 200000 };     // tests set it small to force pieces
export class ChainStage {
  constructor(stages) {
    this.stages = stages;
    this.name = 'chain:' + stages.map((st) => st.name).join('+');
  }
  async forward(session, pos, X, n) {
    const H = X.length / n;
    const per = Math.max(1, Math.floor(CHAIN_FRAME_BYTES.max / (H * 2)));
    if (n <= per) return this._hop(session, pos, X, n);
    const out = new Float32Array(n * H);
    for (let r = 0; r < n; r += per) {
      const k = Math.min(per, n - r);
      out.set(await this._hop(session, pos + r, X.subarray(r * H, (r + k) * H), k), r * H);
    }
    return out;
  }
  async _hop(session, pos, X, n) {
    const H = X.length / n;
    const first = this.stages[0];
    const rid = frameIds++;
    const reply = new Promise((resolve, reject) => {
      const t = setTimeout(() => { done(); reject(new Error(`${this.name}: no reply in 30s`)); }, 30000);
      const done = () => { clearTimeout(t); for (const st of this.stages) st.waits.delete(rid); };
      const w = { resolve: (r) => { done(); resolve(r); }, reject: (e) => { done(); reject(e); } };
      for (const st of this.stages) st.waits.set(rid, w);
    });
    if (first.link.readyState !== undefined && first.link.readyState !== 1) throw new Error(`${first.name}: link closed`);
    first.link.send(encodeFrame({ op: 'forward', session, start_pos: pos, n, hidden: H, wire: 'f16', id: 0,
                                  route: this.stages.slice(1).map((st) => st.name), reply_id: rid,
                                  last: this.stages[this.stages.length - 1].name }, new Uint8Array(toF16(X).buffer)));
    const { blob } = await reply;
    return fromF16(new Uint16Array(blob.buffer, blob.byteOffset, blob.byteLength / 2));
  }
  async reset(session) { for (const st of this.stages) { try { await st.reset(session); } catch (e) {} } }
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

// -- the output layer on the graphics chip (WebGPU) ---------------------------------------
// The 30B's output layer is 151,936 x 2,048 (622 MB in bfloat16): ~0.5-1 s a word in plain
// JS, a few ms on a GPU. Same numbers as makeEdges (bf16 widened exactly, float32 sums,
// lowest id on ties); the norm runs in JS (2,048 values), the big multiply + argmax on the GPU.
const WGSL_HEAD = /* wgsl */`
struct Dims { rows: u32, cols: u32, row0: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;          // rows x cols bf16, two per u32
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn matvec_bf16(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = wid.x + wid.y * 65535u;
  if (r >= d.rows) { return; }
  let half = d.cols / 2u;
  let base = r * half;
  var s = 0.0;
  for (var j = lid.x; j < half; j += 64u) {
    let w = W[base + j];
    s += bitcast<f32>(w << 16u) * x[2u * j] + bitcast<f32>(w & 0xffff0000u) * x[2u * j + 1u];
  }
  part[lid.x] = s;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (lid.x < k) { part[lid.x] += part[lid.x + k]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) { logits[d.row0 + r] = part[0]; }
}
struct ADims { n: u32, chunk: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read_write> best: array<vec2<u32>>;   // (bits of value, index)
@group(0) @binding(2) var<uniform> a: ADims;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
fn better(v: f32, i: u32, w: f32, j: u32) -> bool { return v > w || (v == w && i < j); }
@compute @workgroup_size(256)
fn argmax_part(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let start = wid.x * a.chunk;
  let end = min(start + a.chunk, a.n);
  var v = -3.4e38; var idx = 0xffffffffu;
  for (var i = start + lid.x; i < end; i += 256u) {
    let x = L[i];
    if (better(x, i, v, idx)) { v = x; idx = i; }
  }
  bv[lid.x] = v; bi[lid.x] = idx;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (lid.x < k && better(bv[lid.x + k], bi[lid.x + k], bv[lid.x], bi[lid.x])) {
      bv[lid.x] = bv[lid.x + k]; bi[lid.x] = bi[lid.x + k];
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) { best[wid.x] = vec2<u32>(bitcast<u32>(bv[0]), bi[0]); }
}`;

export async function makeGpuEdges(device, { vocab, hidden: H, eps, embed, head, norm, eos, model }) {
  const cpu = makeEdges({ vocab, hidden: H, eps, embed, head, norm, eos, model });
  const maxBind = device.limits.maxStorageBufferBindingSize;
  const rowBytes = H * 2;
  const perChunk = Math.max(1, Math.min(vocab, Math.floor(maxBind / rowBytes)));
  const mod = device.createShaderModule({ code: WGSL_HEAD });
  const mv = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'matvec_bf16' } });
  const am = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'argmax_part' } });
  const xBuf = device.createBuffer({ size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const logits = device.createBuffer({ size: vocab * 4, usage: GPUBufferUsage.STORAGE });
  const chunks = [];
  device.pushErrorScope('out-of-memory');
  for (let r0 = 0; r0 < vocab; r0 += perChunk) {
    const rows = Math.min(perChunk, vocab - r0);
    const w = device.createBuffer({ size: rows * rowBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(w, 0, head.buffer, head.byteOffset + r0 * rowBytes, rows * rowBytes);
    const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(u, 0, new Uint32Array([rows, H, r0, 0]));
    chunks.push({ rows, bg: device.createBindGroup({ layout: mv.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: w } }, { binding: 1, resource: { buffer: xBuf } },
      { binding: 2, resource: { buffer: logits } }, { binding: 3, resource: { buffer: u } }] }) });
  }
  await device.queue.onSubmittedWorkDone();
  if (await device.popErrorScope()) throw new Error('no room on the graphics chip for the output layer');
  const CH = 2048, parts = Math.ceil(vocab / CH);
  const bestBuf = device.createBuffer({ size: parts * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: parts * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const au = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(au, 0, new Uint32Array([vocab, CH, 0, 0]));
  const abg = device.createBindGroup({ layout: am.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: logits } }, { binding: 1, resource: { buffer: bestBuf } },
    { binding: 2, resource: { buffer: au } }] });
  return {
    ...cpu,
    gpu: true,
    async next(h) {
      let ss = 0;
      for (let i = 0; i < H; i++) ss += h[i] * h[i];
      const inv = 1 / Math.sqrt(ss / H + eps);
      const n = new Float32Array(H);
      for (let i = 0; i < H; i++) n[i] = h[i] * inv * norm[i];
      device.queue.writeBuffer(xBuf, 0, n);
      const enc = device.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(mv);
      for (const c of chunks) { p.setBindGroup(0, c.bg); p.dispatchWorkgroups(Math.min(c.rows, 65535), Math.ceil(c.rows / 65535)); }
      p.setPipeline(am); p.setBindGroup(0, abg); p.dispatchWorkgroups(parts);
      p.end();
      enc.copyBufferToBuffer(bestBuf, 0, read, 0, parts * 8);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const u = new Uint32Array(read.getMappedRange().slice(0));
      read.unmap();
      const f = new Float32Array(u.buffer);
      let bv = -Infinity, bi = 0;
      for (let k = 0; k < parts; k++) {
        const v = f[2 * k], i = u[2 * k + 1];
        if (v > bv || (v === bv && i < bi)) { bv = v; bi = i; }
      }
      return bi;
    },
  };
}
