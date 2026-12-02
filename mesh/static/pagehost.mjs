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
  // 11-28: kept on the device after the first download (checked against the recipe's checksum
  // when saved), so a host that restarts is ready in seconds, not minutes
  const key = `/edges/${encodeURIComponent(model)}/${rec.sha256 || 'nosha'}`;
  let cache = null;
  try { cache = await caches.open('ndcjf-edges-v1'); } catch (e) {}
  if (cache && rec.sha256) {
    try {
      const hit = await cache.match(key);
      if (hit) { const buf = await hit.arrayBuffer(); if (onProgress) onProgress(buf.byteLength, buf.byteLength); return { meta: rec.meta, buf }; }
    } catch (e) {}
  }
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
    if (cache) { try { await cache.put(key, new Response(out)); } catch (e) { /* no room: downloads again next time */ } }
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

// -- the phone's first and last step (11-27, docs/PRIVACY.md) ----------------------------
// A phone can't hold the 1.2 GB output layer, so it keeps a 4-bit copy (groups of 64, ~1/4 the
// size) to find the likely next words, plus the exact rows of the most common words. The
// winner is always picked with the exact rows, using the same arithmetic as makeEdges, so the
// word is the same one the full layer picks. A finalist outside the common words is fetched
// exactly, mixed in with decoy rows, so whoever serves the rows can't tell which was wanted.
// Measured on the 0.6B: the true word was in the 4-bit copy's top 8 every time (2,265 of 2,265).
export const PHONE = { group: 64, common: 20000, finalists: 32, decoys: 15, errFloor: 2, gapX: 3 };
// built row by row, so a phone can squeeze the layer as it streams in (never holding all of it)
export class PhoneHeadBuilder {
  constructor(vocab, H, common = PHONE.common) {
    this.vocab = vocab; this.H = H; this.common = Math.min(common, vocab);
    this.q = new Uint8Array(vocab * H / 2); this.scale = new Float32Array(vocab * H / PHONE.group);
    this.keep = new Uint16Array(this.common * H);
  }
  feed(u16, rowStart) {                       // whole rows, starting at row rowStart
    const { H, q, scale, keep, common } = this, G = PHONE.group, groups = H / G;
    const rows = u16.length / H;
    const bits = new Uint32Array(1), f = new Float32Array(bits.buffer);
    for (let r = 0; r < rows; r++) {
      const v = rowStart + r, src = r * H, base = v * H;
      if (v < common) keep.set(u16.subarray(src, src + H), base);
      for (let g = 0; g < groups; g++) {
        let mx = 0;
        for (let i = 0; i < G; i++) { bits[0] = u16[src + g * G + i] << 16; const a = Math.abs(f[0]); if (a > mx) mx = a; }
        const sc = mx / 7 || 1;
        scale[v * groups + g] = sc;
        for (let i = 0; i < G; i += 2) {
          bits[0] = u16[src + g * G + i] << 16; const a = Math.max(-8, Math.min(7, Math.round(f[0] / sc))) + 8;
          bits[0] = u16[src + g * G + i + 1] << 16; const b = Math.max(-8, Math.min(7, Math.round(f[0] / sc))) + 8;
          q[(base + g * G + i) >> 1] = a | (b << 4);
        }
      }
    }
  }
  finish() { return { q: this.q, scale: this.scale, keep: this.keep, vocab: this.vocab, H: this.H, common: this.common }; }
}
export function buildPhoneHead(headU16, vocab, H, common = PHONE.common) {
  const b = new PhoneHeadBuilder(vocab, H, common);
  b.feed(headU16, 0);
  return b.finish();
}

// The phone's kit straight from Hugging Face's copy (the same recipe the host's edges use):
// the output layer streamed and squeezed in 8 MB pieces, the common rows of the input table,
// the final norm; saved on the phone so it downloads once. Rare rows come later, by range.
// saved on the phone (one download): the squeezed layer, the common rows, the norm
const PHONE_CACHE = 'ndcjf-phone-v1';
export async function savedPhoneKit(model, { base = '', fetchFn = fetch, onProgress = null } = {}) {
  const key = (n) => `/phone/${encodeURIComponent(model)}/${n}`;
  let cache = null;
  try { cache = await caches.open(PHONE_CACHE); } catch (e) {}
  if (cache) {
    try {
      const m = await cache.match(key('meta'));
      if (m) {
        const meta = await m.json();
        const buf = async (n) => { const r = await cache.match(key(n)); if (!r) throw new Error('missing ' + n); return r.arrayBuffer(); };
        const rows = await hubRows(model, { base, fetchFn });
        // 12-01 (live, iPad: Hugging Face said 429 and every question failed): the 4-bit input
        // rows were never saved, so a saved kit had no way to write a rare question word without a
        // lookup. Saved now; a copy saved before this gets just those two files once
        let embed4 = null;
        if (!meta.tied) {
          try { embed4 = { q: new Uint8Array(await buf('embed_q')), scale: new Float32Array(await buf('embed_scale')) }; }
          catch (e) {
            try {
              const f = await sitePhoneKit(model, { base, fetchFn, onProgress, only: ['embed_q', 'embed_scale'] });
              if (f && f.embed_q) { embed4 = { q: new Uint8Array(f.embed_q), scale: new Float32Array(f.embed_scale) };
                try { await cache.put(key('embed_q'), new Response(f.embed_q)); await cache.put(key('embed_scale'), new Response(f.embed_scale)); } catch (e2) {} }
            } catch (e2) { embed4 = null; }
          }
        }
        return { head: { q: new Uint8Array(await buf('q')), scale: new Float32Array(await buf('scale')), keep: new Uint16Array(await buf('keep')),
                         vocab: meta.vocab, H: meta.H, common: meta.common },
                 embedKeep: meta.tied ? null : new Uint16Array(await buf('embed')), embed4, norm: new Float32Array(await buf('norm')),
                 eps: meta.eps, eos: meta.eos, model: meta.model, readRows: rows.readRows, readEmbedRows: rows.readEmbedRows };
      }
    } catch (e) { /* rebuild */ }
  }
  // 11-29: the site's ready-made copy first (~340 MB, every file checked), else build it from
  // Hugging Face's full layer (~700 MB streamed)
  let kit = null;
  try { kit = await sitePhoneKit(model, { base, fetchFn, onProgress }); } catch (e) { kit = null; }
  if (!kit) kit = await hubPhoneKit(model, { base, fetchFn, onProgress });
  if (cache) {
    try {
      const put = (n, b) => cache.put(key(n), new Response(b));
      await put('q', kit.head.q); await put('scale', kit.head.scale); await put('keep', kit.head.keep); await put('norm', kit.norm);
      if (kit.embedKeep) await put('embed', kit.embedKeep);
      if (kit.embed4) { await put('embed_q', kit.embed4.q); await put('embed_scale', kit.embed4.scale); }
      await cache.put(key('meta'), new Response(JSON.stringify({ vocab: kit.head.vocab, H: kit.head.H, common: kit.head.common,
        tied: !kit.embedKeep, eps: kit.eps, eos: kit.eos, model: kit.model })));
    } catch (e) { /* storage full: it works, just downloads again next time */ }
  }
  return kit;
}

// exact rows from Hugging Face by byte range (rare words: the caller mixes in decoys)
export async function hubRows(model, { base = '', fetchFn = fetch } = {}) {
  const rec = await (await fetchFn(`${base}/hub/${encodeURIComponent(model)}/edges.json`)).json();
  const M = rec.meta, rowBytes = M.hidden * 2;
  const segs = []; let at = 0;
  for (const [fi, s, e, op] of rec.parts) { const len = op === 1 ? (e - s) * 2 : e - s; segs.push({ fi, s, e, op, a0: at, a1: at + len }); at += len; }
  const url = (fi) => `https://huggingface.co/${rec.repo}/resolve/${rec.rev}/${rec.files[fi]}`;
  const rowsOf = async (tensorOff, ids) => {
    const out = new Map();
    await Promise.all(ids.map(async (id) => {
      const a = tensorOff + id * rowBytes, g = segs.find((x) => x.op === 0 && a >= x.a0 && a + rowBytes <= x.a1);
      const r = await fetch(url(g.fi), { headers: { Range: `bytes=${g.s + a - g.a0}-${g.s + a - g.a0 + rowBytes - 1}` }, referrerPolicy: 'no-referrer' });
      if (r.status !== 206) throw new Error('Hugging Face: HTTP ' + r.status);
      out.set(id, new Uint16Array(await r.arrayBuffer()));
    }));
    return out;
  };
  // 12-01 plan A: through the site (Cloudflare keeps each row; one request per 16 rows); straight
  // from Hugging Face only if the site can't (plan B)
  const viaSite = async (side, ids) => {
    const out = new Map();
    for (let i = 0; i < ids.length; i += 16) {
      const part = ids.slice(i, i + 16);
      const r = await fetchFn(`${base}/rows`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, side, ids: part }) });
      if (!r.ok) throw new Error('site rows: HTTP ' + r.status);
      const buf = await r.arrayBuffer();
      if (buf.byteLength !== part.length * rowBytes) throw new Error('site rows: short');
      part.forEach((id, k) => out.set(id, new Uint16Array(buf.slice(k * rowBytes, (k + 1) * rowBytes))));
    }
    return out;
  };
  const either = (side, off) => (ids) => viaSite(side, ids).catch(() => rowsOf(off, ids));
  return { meta: M, readRows: either('head', M.head[0]), readEmbedRows: M.tied ? null : either('embed', M.embed[0]) };
}

export async function sitePhoneKit(model, { base = '', fetchFn = fetch, onProgress = null, only = null } = {}) {
  const r = await fetchFn(`${base}/kit/${encodeURIComponent(model)}/meta.json`);
  if (!r.ok) return null;
  const meta = await r.json();
  const total = Object.entries(meta.files).filter(([n]) => !only || only.includes(n)).reduce((a, [, f]) => a + f.bytes, 0);
  let got = 0;
  const file = async (name) => {
    const f = meta.files[name]; if (!f) return null;
    const out = new Uint8Array(f.bytes); let at = 0;
    for (let i = 0; i < f.parts; i++) {
      const pr = await fetchFn(`${base}/kit/${encodeURIComponent(model)}/${name}.${String(i).padStart(2, '0')}.bin`);
      if (!pr.ok) throw new Error('kit piece missing: ' + name + ' ' + i);
      const b = new Uint8Array(await pr.arrayBuffer());
      out.set(b, at); at += b.length; got += b.length; if (onProgress) onProgress(got, total);
    }
    if (at !== f.bytes) throw new Error('kit file short: ' + name);
    const h = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', out))).map((x) => x.toString(16).padStart(2, '0')).join('');
    if (h !== f.sha256) throw new Error('kit file failed its checksum: ' + name);
    return out.buffer;
  };
  if (only) {                                  // 12-01: just these files (a saved kit missing a part)
    const got = await Promise.all(only.map(file));
    return Object.fromEntries(only.map((n, i) => [n, got[i]]));
  }
  const [q, scale, keep, norm, embed, eq, escale] = await Promise.all(['q', 'scale', 'keep', 'norm', 'embed', 'embed_q', 'embed_scale'].map(file));
  const rows = await hubRows(model, { base, fetchFn });
  return { head: { q: new Uint8Array(q), scale: new Float32Array(scale), keep: new Uint16Array(keep), vocab: meta.vocab, H: meta.H, common: meta.common },
           embedKeep: embed ? new Uint16Array(embed) : null, embed4: eq ? { q: new Uint8Array(eq), scale: new Float32Array(escale) } : null,
           norm: new Float32Array(norm), eps: meta.eps, eos: meta.eos, model: meta.model,
           readRows: rows.readRows, readEmbedRows: rows.readEmbedRows };
}

export async function hubPhoneKit(model, { base = '', fetchFn = fetch, onProgress = null, fullEmbed = false } = {}) {
  const rec = await (await fetchFn(`${base}/hub/${encodeURIComponent(model)}/edges.json`)).json();
  const M = rec.meta, H = M.hidden, V = M.vocab, rowBytes = H * 2;
  const segs = []; let at = 0;
  for (const [fi, s, e, op] of rec.parts) { const len = op === 1 ? (e - s) * 2 : e - s; segs.push({ fi, s, e, op, a0: at, a1: at + len }); at += len; }
  const url = (fi) => `https://huggingface.co/${rec.repo}/resolve/${rec.rev}/${rec.files[fi]}`;
  const locate = (aoff, len) => { const g = segs.find((x) => x.op === 0 && aoff >= x.a0 && aoff + len <= x.a1); if (!g) throw new Error('row outside the recipe'); return [url(g.fi), g.s + (aoff - g.a0)]; };
  const range = async (u, start, len) => {
    const r = await fetch(u, { headers: { Range: `bytes=${start}-${start + len - 1}` }, referrerPolicy: 'no-referrer' });
    if (r.status !== 206) throw new Error('Hugging Face: HTTP ' + r.status);
    const b = new Uint8Array(await r.arrayBuffer());
    if (b.length !== len) throw new Error('Hugging Face sent a short piece');
    return b;
  };
  const rowsOf = async (tensorOff, ids) => {
    const out = new Map();
    await Promise.all(ids.map(async (id) => { const [u, off] = locate(tensorOff + id * rowBytes, rowBytes); out.set(id, new Uint16Array((await range(u, off, rowBytes)).buffer)); }));
    return out;
  };
  const builder = new PhoneHeadBuilder(V, H);
  const per = 4096, total = V * rowBytes + (M.tied ? 0 : builder.common * rowBytes);
  let done = 0;
  for (let r = 0; r < V; r += per) {
    const k = Math.min(per, V - r);
    const [u, off] = locate(M.head[0] + r * rowBytes, k * rowBytes);
    builder.feed(new Uint16Array((await range(u, off, k * rowBytes)).buffer), r);
    done += k * rowBytes; if (onProgress) onProgress(done, total);
  }
  let embedKeep = null, embed4 = null;
  if (!M.tied && fullEmbed) {
    // 11-29: the whole input table, 4-bit (rare words' inputs without any lookup)
    const eb = new PhoneHeadBuilder(V, H);
    for (let r = 0; r < V; r += per) {
      const k = Math.min(per, V - r);
      const [u, off] = locate(M.embed[0] + r * rowBytes, k * rowBytes);
      eb.feed(new Uint16Array((await range(u, off, k * rowBytes)).buffer), r);
      done += k * rowBytes; if (onProgress) onProgress(done, total + V * rowBytes);
    }
    const e = eb.finish(); embed4 = { q: e.q, scale: e.scale }; embedKeep = e.keep;
  } else if (!M.tied) {
    embedKeep = new Uint16Array(builder.common * H);
    for (let r = 0; r < builder.common; r += per) {
      const k = Math.min(per, builder.common - r);
      const [u, off] = locate(M.embed[0] + r * rowBytes, k * rowBytes);
      embedKeep.set(new Uint16Array((await range(u, off, k * rowBytes)).buffer), r * H);
      done += k * rowBytes; if (onProgress) onProgress(done, total);
    }
  }
  const ng = segs.find((x) => x.a0 === M.norm[0]);
  const nb = await range(url(ng.fi), ng.s, ng.e - ng.s);
  const dv = new DataView(nb.buffer), norm = new Float32Array(H), nbits = new Uint32Array(norm.buffer);
  for (let i = 0; i < H; i++) nbits[i] = dv.getUint16(2 * i, true) << 16;
  return { head: builder.finish(), embedKeep, embed4, norm, eps: M.eps, eos: M.eos, model: M.model,
           readRows: (ids) => rowsOf(M.head[0], ids), readEmbedRows: M.tied ? null : (ids) => rowsOf(M.embed[0], ids) };
}

// 11-29: the 4-bit pass on the graphics chip (~1 ms a word instead of ~400 ms in JS on a computer):
// scores every word, the page picks the finalists and does the exact pass as before
const WGSL_Q4 = /* wgsl */`
struct Dims { rows: u32, words: u32, groups: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> Q: array<u32>;        // 8 four-bit codes per u32, code+8
@group(0) @binding(1) var<storage, read> S: array<f32>;        // one scale per 64 codes
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> d: Dims;
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn matvec_q4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = wid.x + wid.y * 65535u;
  if (r >= d.rows) { return; }
  var s = 0.0;
  for (var j = lid.x; j < d.words; j += 64u) {
    let w = Q[r * d.words + j];
    let e = j * 8u;
    var t = 0.0;
    for (var k = 0u; k < 8u; k++) { t += (f32((w >> (4u * k)) & 15u) - 8.0) * x[e + k]; }
    s += t * S[r * d.groups + (e / 64u)];
  }
  part[lid.x] = s;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { part[lid.x] += part[lid.x + k]; } workgroupBarrier(); }
  if (lid.x == 0u) { out[r] = part[0]; }
}`;
// 12-02 (measured live, iPad: the pass above took ~123 ms a word, nearly all of the phone's own
// step): one 64-thread group per word meant 152k groups, each doing a few reads and then six
// group-wide syncs, so the syncs cost more than reading the weights. Here a 256-thread group
// scores 8 words (32 threads each, 4 codes words a read), so 8x fewer groups and syncs, and reads
// are wide. Standard WebGPU only (no optional features), any hidden size that's a multiple of 32,
// same numbers as the JS pass up to float rounding (the exact pass that follows decides the word).
export const Q4_ROWS = 8, Q4_LANES = 32;
export const Q4_TIMING = { work: 0, read: 0, n: 0, wide: null };
const WGSL_Q4_WIDE = /* wgsl */`
struct Dims { rows: u32, words: u32, groups: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> Q: array<vec4<u32>>;  // 32 four-bit codes per vec4, code+8
@group(0) @binding(1) var<storage, read> S: array<f32>;        // one scale per 64 codes
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> d: Dims;
var<workgroup> part: array<f32, 256>;
fn dot8(w: u32, xa: vec4<f32>, xb: vec4<f32>) -> f32 {
  let lo = vec4<f32>(f32(w & 15u), f32((w >> 4u) & 15u), f32((w >> 8u) & 15u), f32((w >> 12u) & 15u)) - vec4<f32>(8.0);
  let hi = vec4<f32>(f32((w >> 16u) & 15u), f32((w >> 20u) & 15u), f32((w >> 24u) & 15u), f32(w >> 28u)) - vec4<f32>(8.0);
  return dot(lo, xa) + dot(hi, xb);
}
@compute @workgroup_size(256)
fn matvec_q4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let lane = li & 31u;
  let slot = li >> 5u;
  let r = (wid.x + wid.y * 65535u) * 8u + slot;
  var s = 0.0;
  if (r < d.rows) {
    let quads = d.words / 4u;                     // vec4<u32> reads per row (32 codes each)
    for (var j = lane; j < quads; j += 32u) {
      let w = Q[r * quads + j];
      let e = j * 8u;                             // the row's x, in vec4s: 32 values = 8 vec4s
      let t = dot8(w.x, x[e], x[e + 1u]) + dot8(w.y, x[e + 2u], x[e + 3u])
            + dot8(w.z, x[e + 4u], x[e + 5u]) + dot8(w.w, x[e + 6u], x[e + 7u]);
      s += t * S[r * d.groups + (j * 32u) / 64u];   // 32 codes sit inside one 64-code scale group
    }
  }
  part[li] = s;
  workgroupBarrier();
  for (var k = 16u; k > 0u; k >>= 1u) { if (lane < k) { part[li] += part[li + k]; } workgroupBarrier(); }
  if (lane == 0u && r < d.rows) { out[r] = part[li]; }
}`;
export async function makeQ4Scorer(device, { q, scale, vocab, H }, { wide = H % 32 === 0 && PHONE.group % 32 === 0 } = {}) {
  const words = H / 8, groups = H / PHONE.group;
  device.pushErrorScope('out-of-memory');
  const qb = device.createBuffer({ size: q.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(qb, 0, q.buffer, q.byteOffset, q.byteLength);
  const sb = device.createBuffer({ size: scale.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(sb, 0, scale.buffer, scale.byteOffset, scale.byteLength);
  const xb = device.createBuffer({ size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const ob = device.createBuffer({ size: vocab * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: vocab * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const ub = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(ub, 0, new Uint32Array([vocab, words, groups, 0]));
  await device.queue.onSubmittedWorkDone();
  if (await device.popErrorScope()) throw new Error('no room on the graphics chip for the 4-bit output layer');
  Q4_TIMING.wide = !!wide;
  const mod = device.createShaderModule({ code: wide ? WGSL_Q4_WIDE : WGSL_Q4 });
  if (mod.getCompilationInfo) { const info = await mod.getCompilationInfo(); const bad = info.messages.filter((m) => m.type === 'error');
    if (bad.length) throw new Error('graphics-chip pass did not compile: ' + bad.map((m) => m.lineNum + ': ' + m.message).join('; ').slice(0, 300)); }
  device.pushErrorScope('validation');
  const pl = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'matvec_q4' } });
  const plErr = await device.popErrorScope(); if (plErr) throw new Error('graphics-chip pass not accepted: ' + plErr.message.slice(0, 300));
  const bg = device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: qb } }, { binding: 1, resource: { buffer: sb } }, { binding: 2, resource: { buffer: xb } },
    { binding: 3, resource: { buffer: ob } }, { binding: 4, resource: { buffer: ub } }] });
  let turn = Promise.resolve();
  const run = async (n) => {
    device.queue.writeBuffer(xb, 0, n);
    const enc = device.createCommandEncoder(), p = enc.beginComputePass();
    const groupsN = wide ? Math.ceil(vocab / Q4_ROWS) : vocab;
    p.setPipeline(pl); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.min(groupsN, 65535), Math.ceil(groupsN / 65535)); p.end();
    enc.copyBufferToBuffer(ob, 0, rb, 0, vocab * 4);
    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    // 12-02: the chip's work vs getting the scores back (a Mac takes ~4 ms in all; the iPad ~123)
    await device.queue.onSubmittedWorkDone();
    const t1 = performance.now();
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    Q4_TIMING.work += t1 - t0; Q4_TIMING.read += performance.now() - t1; Q4_TIMING.n += 1;
    return out;
  };
  return (n) => { const r = turn.then(() => run(n)); turn = r.catch(() => {}); return r; };
}

// 12-01 (measured live, iPad Deep Brief: the phone's own step took 130-240 ms a word scoring every
// word on the processor; Safari before iOS 26 has no WebGPU): the same 4-bit pass in WebGL2, which
// every iPhone and iPad Safari runs. One fragment scores 4 words; each word's row is 256 texels
// of 4 bytes (8 four-bit numbers); scores come back as 32-bit floats. Same numbers as the JS pass
// up to float rounding (the exact pass that follows decides the word).
const GLSL_Q4 = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler2D;
uniform usampler2D Q; uniform sampler2D S; uniform sampler2D X;
uniform int vocab; uniform int outW;
out vec4 o;
float rowScore(int v) {
  float total = 0.0;
  int base = v * 256;
  for (int g = 0; g < 32; g++) {
    float t = 0.0;
    for (int k = 0; k < 8; k++) {
      int idx = base + g * 8 + k;
      uvec4 b = texelFetch(Q, ivec2(idx & 4095, idx >> 12), 0);
      int e = (g * 64 + k * 8) >> 2;
      vec4 xa = texelFetch(X, ivec2(e, 0), 0), xb = texelFetch(X, ivec2(e + 1, 0), 0);
      t += (float(b.r & 15u) - 8.0) * xa.x + (float(b.r >> 4u) - 8.0) * xa.y
         + (float(b.g & 15u) - 8.0) * xa.z + (float(b.g >> 4u) - 8.0) * xa.w
         + (float(b.b & 15u) - 8.0) * xb.x + (float(b.b >> 4u) - 8.0) * xb.y
         + (float(b.a & 15u) - 8.0) * xb.z + (float(b.a >> 4u) - 8.0) * xb.w;
    }
    int si = v * 32 + g;
    total += t * texelFetch(S, ivec2(si & 4095, si >> 12), 0).r;
  }
  return total;
}
void main() {
  int frag = int(gl_FragCoord.y) * outW + int(gl_FragCoord.x);
  vec4 r = vec4(0.0);
  for (int j = 0; j < 4; j++) { int v = frag * 4 + j; if (v < vocab) r[j] = rowScore(v); }
  o = r;
}`;
export function makeQ4ScorerGL({ q, scale, vocab, H }) {
  if (H !== 2048 || PHONE.group !== 64) throw new Error('the WebGL pass is built for 2048 numbers in groups of 64');
  const cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(1, 1) : document.createElement('canvas');
  const gl = cv.getContext('webgl2', { antialias: false, depth: false, stencil: false, preserveDrawingBuffer: false });
  if (!gl) throw new Error('no WebGL2');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('WebGL2 here cannot render float numbers');
  const W = 4096, texels = vocab * 256, qh = Math.ceil(texels / W), sh = Math.ceil(vocab * 32 / W);
  if (qh > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error('the 4-bit layer is too big for a texture here');
  const sh_ = (type, src) => { const x = gl.createShader(type); gl.shaderSource(x, src); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error('WebGL shader: ' + gl.getShaderInfoLog(x)); return x; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh_(gl.VERTEX_SHADER, '#version 300 es\nin vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }'));
  gl.attachShader(prog, sh_(gl.FRAGMENT_SHADER, GLSL_Q4));
  gl.linkProgram(prog); if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('WebGL link: ' + gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const tex = (unit, internal, fmt, type, w, h, data) => {
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, fmt, type, data);
    return t;
  };
  // the textures need whole rows: pad the last one
  const qPad = q.byteLength === W * qh * 4 ? q : (() => { const b = new Uint8Array(W * qh * 4); b.set(q); return b; })();
  const sPad = scale.length === W * sh ? scale : (() => { const b = new Float32Array(W * sh); b.set(scale); return b; })();
  tex(0, gl.RGBA8UI, gl.RGBA_INTEGER, gl.UNSIGNED_BYTE, W, qh, new Uint8Array(qPad.buffer, qPad.byteOffset, W * qh * 4));
  tex(1, gl.R32F, gl.RED, gl.FLOAT, W, sh, sPad);
  const xTex = tex(2, gl.RGBA32F, gl.RGBA, gl.FLOAT, H / 4, 1, new Float32Array(H));
  if (gl.getError() !== gl.NO_ERROR) throw new Error('no room on the graphics chip for the 4-bit output layer');
  gl.uniform1i(gl.getUniformLocation(prog, 'Q'), 0); gl.uniform1i(gl.getUniformLocation(prog, 'S'), 1); gl.uniform1i(gl.getUniformLocation(prog, 'X'), 2);
  const outW = 256, outH = Math.ceil(vocab / 4 / outW);
  gl.uniform1i(gl.getUniformLocation(prog, 'vocab'), vocab); gl.uniform1i(gl.getUniformLocation(prog, 'outW'), outW);
  const target = gl.createTexture(); gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, target);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, outW, outH, 0, gl.RGBA, gl.FLOAT, null);
  const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('WebGL2 here cannot write float numbers');
  const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, 'p'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.viewport(0, 0, outW, outH);
  const buf = new Float32Array(outW * outH * 4);
  let turn = Promise.resolve();
  const run = async (n) => {
    if (gl.isContextLost()) throw new Error('the graphics chip reset (WebGL context lost)');
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, xTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, H / 4, 1, gl.RGBA, gl.FLOAT, n);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.readPixels(0, 0, outW, outH, gl.RGBA, gl.FLOAT, buf);
    return buf.slice(0, vocab);
  };
  return (n) => { const r = turn.then(() => run(n)); turn = r.catch(() => {}); return r; };
}

// readRows(ids) -> Map(id -> Uint16Array(H)) of exact bf16 rows (the caller adds the decoys)
export function makePhoneEdges({ head, embedKeep = null, embed4 = null, norm, eps, eos, model, readRows, readEmbedRows = null, scorer = null, lookups = true }) {
  const { q, scale, keep, vocab, H, common } = head;
  const G = PHONE.group, groups = H / G;
  const bits = new Uint32Array(H), row = new Float32Array(bits.buffer);
  const widenFrom = (u16, off) => { for (let i = 0; i < H; i++) bits[i] = u16[off + i] << 16; return row; };
  const fetched = new Map();                  // rare rows already fetched this session
  // 11-29 (live: "Hugging Face: HTTP 429" ended an answer mid-way): a refused lookup is tried
  // again after a pause (twice) before it counts as failed
  // 11-29 (live: every refused lookup waited ~4.5 s and an answer crawled at 0.1 words/s): after
  // a lookup stays refused, none are tried for 10 minutes; rare words use the 4-bit score meanwhile
  let refusedUntil = 0;
  const patient = async (reader, list) => {
    if (Date.now() < refusedUntil) throw new Error('lookups paused: Hugging Face refused recently');
    for (let k = 0; ; k++) {
      try { return await reader(list); }
      catch (e) {
        if (k >= 1) { refusedUntil = Date.now() + 10 * 60000; throw e; }
        await new Promise((ok) => setTimeout(ok, 1000));
      }
    }
  };
  const withDecoys = async (ids, reader) => {
    const want = new Set(ids);
    for (const id of ids) for (let k = 0; k < PHONE.decoys; k++) want.add(common + Math.floor(Math.random() * (vocab - common)));
    const got = await patient(reader, [...want].sort(() => Math.random() - 0.5));
    for (const id of ids) fetched.set(id, got.get(id));
    return got;
  };
  // 11-30: a row handed out is its own copy, made when it's read: the shared buffer was copied a
  // step later, and when several answers asked at the same instant (their words sent together)
  // one could overwrite another's row in between (jumbled words, phone test)
  const widenCopy = (u16, off) => new Float32Array(widenFrom(u16, off));
  const exactRow = async (id, embedSide) => {
    if (embedSide && embedKeep) {
      if (id < common) return widenCopy(embedKeep, id * H);
      if (embed4 && (!lookups || !readEmbedRows)) return row4(embed4.q, embed4.scale, id);   // 4-bit input row, no lookup
      // 12-01 (live, iPad: a Deep Brief failed after 3 tries with "lookups paused: Hugging Face
      // refused"): a rare word in the question whose exact row can't be fetched uses the 4-bit
      // copy, like rare words in the answer already did, instead of failing the whole answer
      try { const got = await withDecoys([id], readEmbedRows); return widenCopy(got.get(id), 0); }
      catch (e) { if (!embed4) throw e; this_stats().approxIn = (this_stats().approxIn || 0) + 1; return row4(embed4.q, embed4.scale, id); }
    }
    if (id < common) return widenCopy(keep, id * H);
    if (!fetched.has(id)) {
      try { await withDecoys([id], readRows); }
      catch (e) { this_stats().approxIn = (this_stats().approxIn || 0) + 1; return row4(q, scale, id); }   // tied: the head's 4-bit row is the input row
    }
    return widenCopy(fetched.get(id), 0);
  };
  const row4 = (qa, sa, id) => {
    const out = new Float32Array(H), qb = (id * H) >> 1, sb = id * groups;
    for (let g = 0; g < groups; g++) { const sc = sa[sb + g], o = qb + ((g * G) >> 1);
      for (let i = 0; i < G / 2; i++) { const byte = qa[o + i]; out[g * G + 2 * i] = ((byte & 15) - 8) * sc; out[g * G + 2 * i + 1] = ((byte >> 4) - 8) * sc; } }
    return out;
  };
  const stats = { rare: 0, words: 0 };
  const this_stats = () => stats;
  return {
    vocab, hidden: H, model, eos: new Set(eos || []), phone: true,
    stats,
    async embed(id) { return exactRow(id, !!embedKeep); },
    async next(h) {
      let ss = 0;
      for (let i = 0; i < H; i++) ss += h[i] * h[i];
      const inv = 1 / Math.sqrt(ss / H + eps);
      const n = new Float32Array(H);
      for (let i = 0; i < H; i++) n[i] = h[i] * inv * norm[i];
      // 4-bit pass: the likely words (on the graphics chip when there is one)
      const K = PHONE.finalists, topV = new Float64Array(K).fill(-Infinity), topI = new Int32Array(K);
      let floor = -Infinity, fi = 0;
      // 12-02 (Butch: where the iPad's ~126 ms a word goes): graphics chip vs the scan vs the exact check
      const tA = performance.now();
      const all = scorer ? await scorer(n) : null;
      const tB = performance.now();
      for (let v = 0; v < vocab; v++) {
        let s = 0;
        if (all) s = all[v];
        else {
          const qb = (v * H) >> 1, sb = v * groups;
          for (let g = 0; g < groups; g++) {
            let t = 0;
            const o = qb + ((g * G) >> 1), ni = g * G;
            for (let i = 0; i < G / 2; i++) { const byte = q[o + i]; t += ((byte & 15) - 8) * n[ni + 2 * i] + ((byte >> 4) - 8) * n[ni + 2 * i + 1]; }
            s += t * scale[sb + g];
          }
        }
        if (s > floor) {
          topV[fi] = s; topI[fi] = v;
          floor = Infinity; for (let k = 0; k < K; k++) if (topV[k] < floor) { floor = topV[k]; fi = k; }
        }
      }
      // exact pass: common finalists first (rows on hand); a rare finalist is fetched only if
      // its 4-bit score is close enough to the best exact one to beat it (the gap allowed is
      // 3x the biggest 4-bit error seen so far on this device, at least ERR_FLOOR)
      const tC = performance.now();
      const approx = new Map(); for (let k = 0; k < K; k++) approx.set(topI[k], topV[k]);
      const exact = new Map();
      const score = (w) => { let sum = 0; for (let i = 0; i < H; i++) sum += n[i] * w[i]; return sum; };
      let bestC = -Infinity;
      for (const [id, a] of approx) {
        if (id >= common && !fetched.has(id)) continue;
        const e = score(id < common ? widenFrom(keep, id * H) : widenFrom(fetched.get(id), 0));
        exact.set(id, e); if (e > bestC) bestC = e;
        this.stats.maxErr = Math.max(this.stats.maxErr || 0, Math.abs(e - a));
      }
      const gap = Math.max(PHONE.errFloor, PHONE.gapX * (this.stats.maxErr || 0));
      const rare = [...approx].filter(([id, a]) => !exact.has(id) && a >= bestC - gap).map(([id]) => id);
      if (rare.length && !lookups) {
        // 11-29: a computer's first questions (its exact copy still downloading) don't look rare
        // words up one by one (live: each took seconds and an answer ran at 0.2 words/s)
        this.stats.approx = (this.stats.approx || 0) + rare.length;
        for (const id of rare) exact.set(id, approx.get(id));
      } else if (rare.length) {
        try {
          await withDecoys(rare, readRows); this.stats.rare += rare.length;
          for (const id of rare) exact.set(id, score(widenFrom(fetched.get(id), 0)));
        } catch (e) {
          // still refused: score those rare words with the 4-bit copy instead of failing the
          // answer (the common words, nearly every word, stay exact)
          this.stats.approx = (this.stats.approx || 0) + rare.length;
          for (const id of rare) exact.set(id, approx.get(id));
        }
      }
      this.stats.words += 1;
      const tD = performance.now(), sp = this.stats;
      sp.gpuMs = (sp.gpuMs || 0) + (all ? tB - tA : 0); sp.scanMs = (sp.scanMs || 0) + (tC - tB);
      sp.exactMs = (sp.exactMs || 0) + (tD - tC); sp.picks = (sp.picks || 0) + 1;
      sp.gpuWorkMs = Q4_TIMING.work; sp.gpuReadMs = Q4_TIMING.read; sp.gpuPasses = Q4_TIMING.n; sp.gpuWide = Q4_TIMING.wide;
      // the winner, in id order (lowest id wins a tie, like makeEdges)
      let best = -Infinity, arg = -1;
      for (const id of [...exact.keys()].sort((a, b) => a - b)) if (exact.get(id) > best) { best = exact.get(id); arg = id; }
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
      // 11-30: one-word steps of different conversations run together here too (stepJoined)
      if (n === 1 && engine.stepJoined) return engine.stepJoined(session, pos, X);
      const run = async () => {
        engine.useSession(session);
        if (n > 1 && engine.forwardBatch) return engine.forwardBatch(X, n, pos);
        const out = new Float32Array(n * H);
        for (let r = 0; r < n; r++) out.set(await engine.forward(X.subarray(r * H, (r + 1) * H), pos + r), r * H);
        return out;
      };
      // one caller at a time on the engine (a question's opening words while others step)
      return engine.exclusive ? engine.exclusive(run) : run();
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

let frameIds = 1;
export const HOP_QUIET = { ms: 30000, maxMs: 180000 };    // tests set them short
export const REMOTE_FRAME_BYTES = { max: 200000 };   // tests set it small to force pieces
export const LOAD_STALL = { ms: 5 * 60000 };          // tests set it short      // unique across every device link: a chain's reply can come back on any of them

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
      if (header.op === 'progress') {                     // a long load: still alive, and how far (11-27: the app shows it)
        if (header.total > 0) {
          const now = Date.now(), p = this.progress;
          this.progress = { got: +header.got || 0, total: +header.total, t: now,
                            got0: p && p.total === +header.total ? p.got0 : +header.got || 0, t0: p && p.total === +header.total ? p.t0 : now };
        }
        return;
      }
      if (header.op === 'rtc') { if (this.onOther) this.onOther(header, blob); return; }   // a link to another device
      const w = this.waits.get(header.id);
      if (!w) { if (header.op === 'forward' && (header.ok === false || header.to_slot || header.to_asker) && this.onOther) this.onOther(header, blob); return; }   // an asker's step failed, or a hop the host passes on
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
    // 11-28 (live: the Mac's load froze at 17 of 19 layers for 90 minutes and nothing noticed):
    // a load whose progress doesn't move for STALL_MS fails, so the crew re-plans
    const started = Date.now();
    let lastGot = -1, lastAt = started, timer = null;
    const stalled = new Promise((_, reject) => {
      timer = setInterval(() => {
        const p = this.progress, got = p ? p.got : -1;
        if (got !== lastGot) { lastGot = got; lastAt = Date.now(); return; }
        const limit = got < 0 ? LOAD_STALL.ms * 2 : LOAD_STALL.ms;
        if (Date.now() - lastAt > limit) reject(new Error(`${this.name}: loading stalled (no progress for ${Math.round(limit / 60000)} min)`));
      }, Math.min(15000, LOAD_STALL.ms / 4));
    });
    try {
      const { header } = await Promise.race([this.call({ op: 'hello', proto: 1, name: this.name, model, start, end, session: 'probe',
                                                         warm: false, max_ctx: maxCtx, ...extra }, undefined, 3600e3), stalled]);
      this.layers = [start, end];
      return header;
    } finally { clearInterval(timer); }
  }
  async forward(session, pos, X, n) {
    const H = X.length / n;
    // 11-28 (live: "trying to send message larger than max message size" on a Deep Brief
    // prompt): every link has a message cap (WebRTC ~256 KB, the relay ~1 MB), so long prompts
    // always go in pieces, each continuing where the last stopped
    const per = Math.max(1, Math.floor(REMOTE_FRAME_BYTES.max / (H * 2)));
    if (n > per) {
      const out = new Float32Array(n * H);
      for (let r = 0; r < n; r += per) {
        const k = Math.min(per, n - r);
        out.set(await this.forward(session, pos + r, X.subarray(r * H, (r + k) * H), k), r * H);
      }
      return out;
    }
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
    // 12-01 (test: 4 private answers + 1 text answer at once on slow devices: each device works
    // through the queued openings one by one, and the last reply came back 2 ms after a fixed
    // 30 s limit; every retry then piled the same work on again): a step fails only when the
    // chain has gone quiet for 30 s (its last device answers nothing at all, for anyone), or
    // after 3 minutes whatever happens
    const sent = Date.now();
    const reply = new Promise((resolve, reject) => {
      const t = setInterval(() => {
        const now = Date.now(), heard = Math.max(...this.stages.map((st) => st.lastHeard || 0));
        if (now - sent < HOP_QUIET.ms) return;
        if (now - heard < HOP_QUIET.ms && now - sent < HOP_QUIET.maxMs) return;
        done(); reject(new Error(`${this.name}: no reply in ${Math.round((now - sent) / 1000)}s`));
      }, 1000);
      const done = () => { clearInterval(t); for (const st of this.stages) st.waits.delete(rid); };
      const w = { resolve: (r) => { done(); resolve(r); }, reject: (e) => { done(); reject(e); } };
      for (const st of this.stages) st.waits.set(rid, w);
    });
    if (first.link.readyState !== undefined && first.link.readyState !== 1) throw new Error(`${first.name}: link closed`);
    first.link.send(encodeFrame({ op: 'forward', session, start_pos: pos, n, hidden: H, wire: 'f16', id: 0,
                                  route: this.stages.slice(1).map((st) => st.name), reply_id: rid, ...(this.byHost ? { by_host: this.byHost } : {}),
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
  // 11-28 (live: "Buffer already has an outstanding map pending"): a Deep Brief runs several
  // answers at once and they share this one output layer and its buffers, so they take turns
  let turn = Promise.resolve();
  const pick = async (h) => {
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
  };
  return {
    ...cpu,
    gpu: true,
    next(h) {
      const run = turn.then(() => pick(h));
      turn = run.catch(() => {});
      return run;
    },
  };
}
