"""WebGPU Qwen3 block: WGSL kernels + the browser-side engine.

This is the piece that turns a browser tab into a worker. One block per layer:

    h   = rmsnorm(x, in_norm)
    q,k,v = W_q h, W_k h, W_v h        (int8 weights, f32 activations)
    q,k = qk_norm_rope(q,k, position)
    kv_write(k, v, position)
    a   = attention(q, k_cache, v_cache, position)
    x   = x + W_o a
    h   = rmsnorm(x, post_norm)
    x   = x + W_down( silu(W_gate h) * W_up h )

Everything is one command encoder per token, with uniform buffers created once
per op so no write races against a submit.
"""

SHADER = r"""
struct MatvecParams { rows: u32, cols: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> w8: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> yout: array<f32>;
@group(0) @binding(4) var<uniform> mp: MatvecParams;
var<workgroup> red: array<f32, 128>;

// Four rows per workgroup, 32 threads per row. Each thread reads whole 32-bit
// words (4 int8 weights), neighbouring threads read neighbouring words, and a
// row's partial sums are combined in 5 steps. The previous kernel gave every
// row its own 128-thread workgroup that did ~2 loads per thread and then 7
// barrier steps: ~13k such workgroups per layer, ~1.3 GB/s on an iPhone.
const MV_ROWS: u32 = 4u;

fn i8x4(p: u32) -> vec4<f32> {
  return vec4<f32>(f32(bitcast<i32>(p << 24u) >> 24u), f32(bitcast<i32>(p << 16u) >> 24u),
                   f32(bitcast<i32>(p << 8u) >> 24u), f32(bitcast<i32>(p) >> 24u));
}

fn w_byte(i: u32) -> f32 {          // scalar fallback: weight #i of the tensor
  let word = w8[i >> 4u][(i >> 2u) & 3u];
  return f32(bitcast<i32>((word >> ((i & 3u) * 8u)) << 24u) >> 24u);
}

fn x_at(i: u32) -> f32 { return xin[i >> 2u][i & 3u]; }

@compute @workgroup_size(128)
fn matvec_i8(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x / 32u;
  let t = lid.x % 32u;
  let row = wg.x * MV_ROWS + r;
  var acc = 0.0;
  if (row < mp.rows) {
    let base = row * mp.cols;
    if ((mp.cols & 15u) == 0u) {
      // 16 weights per load: one vec4<u32> of int8 against four vec4<f32> of x.
      let n16 = mp.cols >> 4u;
      let wbase = base >> 4u;
      var j = t;
      loop {
        if (j >= n16) { break; }
        let p = w8[wbase + j];
        let xi = j * 4u;
        acc = acc + dot(i8x4(p.x), xin[xi]) + dot(i8x4(p.y), xin[xi + 1u])
                  + dot(i8x4(p.z), xin[xi + 2u]) + dot(i8x4(p.w), xin[xi + 3u]);
        j = j + 32u;
      }
    } else {
      var i = t;
      loop {
        if (i >= mp.cols) { break; }
        acc = acc + w_byte(base + i) * x_at(i);
        i = i + 32u;
      }
    }
  }
  red[lid.x] = acc;
  workgroupBarrier();
  var stride = 16u;
  loop {
    if (stride == 0u) { break; }
    if (t < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (t == 0u && row < mp.rows) { yout[row] = red[lid.x] * scales[row]; }
}

// Variant for auto-tuning: 8 rows per workgroup, 16 threads per row, two
// independent 16-weight loads per iteration. Each device times both variants
// on its own matrices at load and keeps the faster one per matrix type.
const MV8_ROWS: u32 = 8u;
@compute @workgroup_size(128)
fn matvec_i8_r8(@builtin(workgroup_id) wg: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x / 16u;
  let t = lid.x % 16u;
  let row = wg.x * MV8_ROWS + r;
  var a0 = 0.0;
  var a1 = 0.0;
  if (row < mp.rows) {
    let base = row * mp.cols;
    if ((mp.cols & 15u) == 0u) {
      let n16 = mp.cols >> 4u;
      let wbase = base >> 4u;
      var j = t;
      loop {
        if (j >= n16) { break; }
        let p = w8[wbase + j];
        let xi = j * 4u;
        a0 = a0 + dot(i8x4(p.x), xin[xi]) + dot(i8x4(p.y), xin[xi + 1u])
                + dot(i8x4(p.z), xin[xi + 2u]) + dot(i8x4(p.w), xin[xi + 3u]);
        let j2 = j + 16u;
        if (j2 < n16) {
          let p2 = w8[wbase + j2];
          let xj = j2 * 4u;
          a1 = a1 + dot(i8x4(p2.x), xin[xj]) + dot(i8x4(p2.y), xin[xj + 1u])
                  + dot(i8x4(p2.z), xin[xj + 2u]) + dot(i8x4(p2.w), xin[xj + 3u]);
        }
        j = j + 32u;
      }
    } else {
      var k = t;
      loop {
        if (k >= mp.cols) { break; }
        a0 = a0 + w_byte(base + k) * x_at(k);
        k = k + 16u;
      }
    }
  }
  red[lid.x] = a0 + a1;
  workgroupBarrier();
  var stride = 8u;
  loop {
    if (stride == 0u) { break; }
    if (t < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (t == 0u && row < mp.rows) { yout[row] = red[lid.x] * scales[row]; }
}

// Q4: 8 weights per u32 (nibble i = weight 8j+i, stored +8), one f32 scale per
// 64 weights (8 words) of a row. Same bindings as matvec_i8: w8 holds the
// packed words as vec4<u32> (4 words = 32 weights), scales has rows*cols/64.
fn q4dot(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
  let lo = vec4<f32>(f32(w & 15u), f32((w >> 4u) & 15u), f32((w >> 8u) & 15u), f32((w >> 12u) & 15u)) - 8.0;
  let hi = vec4<f32>(f32((w >> 16u) & 15u), f32((w >> 20u) & 15u), f32((w >> 24u) & 15u), f32((w >> 28u) & 15u)) - 8.0;
  return dot(lo, a) + dot(hi, b);
}

@compute @workgroup_size(128)
fn matvec_q4(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x / 32u;
  let t = lid.x % 32u;
  let row = wg.x * MV_ROWS + r;
  var acc = 0.0;
  if (row < mp.rows) {
    let n32 = mp.cols >> 5u;              // vec4<u32> per row (32 weights each)
    let ngroups = mp.cols >> 6u;          // 64-weight groups per row
    let wbase = row * n32;
    let sbase = row * ngroups;
    var j = t;
    loop {
      if (j >= n32) { break; }
      let p = w8[wbase + j];
      let xi = j * 8u;                    // 32 weights = 8 vec4 of x
      let part = q4dot(p.x, xin[xi], xin[xi + 1u]) + q4dot(p.y, xin[xi + 2u], xin[xi + 3u])
               + q4dot(p.z, xin[xi + 4u], xin[xi + 5u]) + q4dot(p.w, xin[xi + 6u], xin[xi + 7u]);
      acc = acc + part * scales[sbase + (j >> 1u)];
      j = j + 32u;
    }
  }
  red[lid.x] = acc;
  workgroupBarrier();
  var stride = 16u;
  loop {
    if (stride == 0u) { break; }
    if (t < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (t == 0u && row < mp.rows) { yout[row] = red[lid.x]; }
}


// Batched matvec: nr input rows (x = nr rows of `cols`, y = nr rows of `rows`)
// in one pass, so each weight word is read once and used for every row.
// nr lives in _pad0 of the uniform. Same bindings/layout as matvec_i8.
override NR: u32 = 8u;   // rows per pass, set per pipeline (loops unroll)
var<workgroup> red_b: array<f32, 1024>;   // NR x 128 partial sums
// Combine all NR rows' partials together: one barrier ladder, not NR.
fn reduce_all(lid: u32, t: u32, row: u32, acc: array<f32, 8>, scale: f32) {
  for (var k = 0u; k < NR; k = k + 1u) { red_b[k * 128u + lid] = acc[k]; }
  workgroupBarrier();
  var stride = 16u;
  loop {
    if (stride == 0u) { break; }
    if (t < stride) {
      for (var k = 0u; k < NR; k = k + 1u) {
        red_b[k * 128u + lid] = red_b[k * 128u + lid] + red_b[k * 128u + lid + stride];
      }
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (t == 0u && row < mp.rows) {
    for (var k = 0u; k < NR; k = k + 1u) { yout[k * mp.rows + row] = red_b[k * 128u + lid] * scale; }
  }
}

@compute @workgroup_size(128)
fn matvec_i8_nr(@builtin(workgroup_id) wg: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x / 32u;
  let t = lid.x % 32u;
  let row = wg.x * MV_ROWS + r;
  let c4 = mp.cols >> 2u;
  var acc: array<f32, 8>;
  for (var k = 0u; k < 8u; k = k + 1u) { acc[k] = 0.0; }
  if (row < mp.rows) {
    let base = row * mp.cols;
    if ((mp.cols & 15u) == 0u) {
      let n16 = mp.cols >> 4u;
      let wbase = base >> 4u;
      var j = t;
      loop {
        if (j >= n16) { break; }
        let p = w8[wbase + j];
        let w0 = i8x4(p.x); let w1 = i8x4(p.y); let w2 = i8x4(p.z); let w3 = i8x4(p.w);
        let xi = j * 4u;
        for (var k = 0u; k < NR; k = k + 1u) {
          let xb = k * c4 + xi;
          acc[k] = acc[k] + dot(w0, xin[xb]) + dot(w1, xin[xb + 1u])
                          + dot(w2, xin[xb + 2u]) + dot(w3, xin[xb + 3u]);
        }
        j = j + 32u;
      }
    } else {
      var i = t;
      loop {
        if (i >= mp.cols) { break; }
        let w = w_byte(base + i);
        for (var k = 0u; k < NR; k = k + 1u) { acc[k] = acc[k] + w * x_at(k * mp.cols + i); }
        i = i + 32u;
      }
    }
  }
  let sc = select(0.0, scales[row], row < mp.rows);
  reduce_all(lid.x, t, row, acc, sc);
}

fn q4lo(w: u32) -> vec4<f32> {
  return vec4<f32>(f32(w & 15u), f32((w >> 4u) & 15u), f32((w >> 8u) & 15u), f32((w >> 12u) & 15u)) - 8.0;
}
fn q4hi(w: u32) -> vec4<f32> {
  return vec4<f32>(f32((w >> 16u) & 15u), f32((w >> 20u) & 15u), f32((w >> 24u) & 15u), f32((w >> 28u) & 15u)) - 8.0;
}

@compute @workgroup_size(128)
fn matvec_q4_nr(@builtin(workgroup_id) wg: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x / 32u;
  let t = lid.x % 32u;
  let row = wg.x * MV_ROWS + r;
  let c4 = mp.cols >> 2u;
  var acc: array<f32, 8>;
  for (var k = 0u; k < 8u; k = k + 1u) { acc[k] = 0.0; }
  if (row < mp.rows) {
    let n32 = mp.cols >> 5u;
    let ngroups = mp.cols >> 6u;
    let wbase = row * n32;
    let sbase = row * ngroups;
    var j = t;
    loop {
      if (j >= n32) { break; }
      let p = w8[wbase + j];
      let l0 = q4lo(p.x); let h0 = q4hi(p.x); let l1 = q4lo(p.y); let h1 = q4hi(p.y);
      let l2 = q4lo(p.z); let h2 = q4hi(p.z); let l3 = q4lo(p.w); let h3 = q4hi(p.w);
      let sc = scales[sbase + (j >> 1u)];
      for (var k = 0u; k < NR; k = k + 1u) {
        let xi = k * c4 + j * 8u;
        let part = dot(l0, xin[xi]) + dot(h0, xin[xi + 1u]) + dot(l1, xin[xi + 2u]) + dot(h1, xin[xi + 3u])
                 + dot(l2, xin[xi + 4u]) + dot(h2, xin[xi + 5u]) + dot(l3, xin[xi + 6u]) + dot(h3, xin[xi + 7u]);
        acc[k] = acc[k] + part * sc;
      }
      j = j + 32u;
    }
  }
  reduce_all(lid.x, t, row, acc, 1.0);
}

struct NormParams { n: u32, eps: f32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> nx: array<f32>;
@group(0) @binding(1) var<storage, read> nw: array<f32>;
@group(0) @binding(2) var<storage, read_write> ny: array<f32>;
@group(0) @binding(3) var<uniform> np: NormParams;

@compute @workgroup_size(128)
fn rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
  var sum = 0.0;
  var i = lid.x;
  loop {
    if (i >= np.n) { break; }
    sum = sum + nx[i] * nx[i];
    i = i + 128u;
  }
  red[lid.x] = sum;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let mean = red[0] / f32(np.n);
  let scale = 1.0 / sqrt(mean + np.eps);
  var j = lid.x;
  loop {
    if (j >= np.n) { break; }
    ny[j] = nx[j] * scale * nw[j];
    j = j + 128u;
  }
}


// One workgroup per row; row r reads/writes at r*n.
@compute @workgroup_size(128)
fn rmsnorm_nr(@builtin(workgroup_id) wg: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>) {
  let o = wg.x * np.n;
  var sum = 0.0;
  var i = lid.x;
  loop {
    if (i >= np.n) { break; }
    sum = sum + nx[o + i] * nx[o + i];
    i = i + 128u;
  }
  red[lid.x] = sum;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let mean = red[0] / f32(np.n);
  let scale = 1.0 / sqrt(mean + np.eps);
  var j = lid.x;
  loop {
    if (j >= np.n) { break; }
    ny[o + j] = nx[o + j] * scale * nw[j];
    j = j + 128u;
  }
}

// Per-head RMSNorm followed by RoPE, applied in place on q (and separately k).
// Params: heads, head_dim, position, theta, and whether k uses kv heads.
struct RopeParams { heads: u32, head_dim: u32, position: u32, theta: f32 };
@group(0) @binding(0) var<storage, read_write> rq: array<f32>;
@group(0) @binding(1) var<storage, read> rw: array<f32>;
@group(0) @binding(2) var<uniform> rp: RopeParams;

@compute @workgroup_size(128)
fn qk_norm_rope(@builtin(workgroup_id) wg: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>) {
  let head = wg.x;
  let hd = rp.head_dim;
  let half = hd / 2u;
  let base = head * hd;
  var sum = 0.0;
  var i = lid.x;
  loop {
    if (i >= hd) { break; }
    let v = rq[base + i];
    sum = sum + v * v;
    i = i + 128u;
  }
  red[lid.x] = sum;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let inv = 1.0 / sqrt(red[0] / f32(hd) + 1e-6);
  // HF rotate_half: pairs are (i, i + hd/2), frequency depends on i only.
  if (lid.x < half) {
    let a = rq[base + lid.x] * inv * rw[lid.x];
    let b = rq[base + lid.x + half] * inv * rw[lid.x + half];
    let freq = 1.0 / pow(rp.theta, f32(lid.x * 2u) / f32(hd));
    let angle = f32(rp.position) * freq;
    let c = cos(angle);
    let s = sin(angle);
    rq[base + lid.x] = a * c - b * s;
    rq[base + lid.x + half] = b * c + a * s;
  }
}

struct KvParams { kv_dim: u32, position: u32, max_ctx: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> kv_new: array<f32>;
@group(0) @binding(1) var<storage, read_write> kv_cache: array<f32>;
@group(0) @binding(2) var<uniform> kp: KvParams;

@compute @workgroup_size(128)
fn kv_write(@builtin(local_invocation_id) lid: vec3<u32>) {
  var i = lid.x;
  loop {
    if (i >= kp.kv_dim) { break; }
    kv_cache[kp.position * kp.kv_dim + i] = kv_new[i];
    i = i + 128u;
  }
}

struct AttnParams { kv_heads: u32, group: u32, head_dim: u32, position: u32,
                    max_ctx: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> aq: array<f32>;
@group(0) @binding(1) var<storage, read> ak: array<f32>;
@group(0) @binding(2) var<storage, read> av: array<f32>;
@group(0) @binding(3) var<storage, read_write> ao: array<f32>;
@group(0) @binding(4) var<uniform> ap: AttnParams;
// one slot per position of the conversation: ATTN_MAX_CTX in JS must match.
// 11-21: this was 1024, and a follow-up past 1,024 tokens wrote outside it ->
// garbage numbers -> the answer came back as "!!!!". 2048 x 4 B = 8 KB of the
// 16 KB every WebGPU device guarantees.
var<workgroup> scores: array<f32, 2048>;
var<workgroup> scratch: array<f32, 2>;
var<workgroup> sred: array<f32, 128>;   // softmax max / sum across the workgroup

@compute @workgroup_size(128)
fn attention(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
  // One workgroup per QUERY head (11-21: was one per kv head looping over its
  // `group` query heads; with 4 kv heads a long prompt kept 4 workgroups busy).
  let kv_head = wg.x / ap.group;
  let g0 = wg.x % ap.group;
  let hd = ap.head_dim;
  let kv_dim = ap.kv_heads * hd;
  let t_end = ap.position + 1u;
  let scale = 1.0 / sqrt(f32(hd));
  let kv_base = kv_head * hd;

  for (var g = g0; g < g0 + 1u; g = g + 1u) {
    let q_base = (kv_head * ap.group + g) * hd;
    // scores[t] = q . k_t / sqrt(hd)
    var t = lid.x;
    loop {
      if (t >= t_end) { break; }
      var dot = 0.0;
      var d = 0u;
      loop {
        if (d >= hd) { break; }
        dot = dot + aq[q_base + d] * ak[t * kv_dim + kv_base + d];
        d = d + 1u;
      }
      scores[t] = dot * scale;
      t = t + 128u;
    }
    workgroupBarrier();
    // softmax with all 128 threads (11-21: thread 0 alone looped over every
    // earlier token while 127 waited; long chats got slower and slower)
    var lm = -3.4e38;
    var j = lid.x;
    loop {
      if (j >= t_end) { break; }
      lm = max(lm, scores[j]);
      j = j + 128u;
    }
    sred[lid.x] = lm;
    workgroupBarrier();
    var st = 64u;
    loop {
      if (st == 0u) { break; }
      if (lid.x < st) { sred[lid.x] = max(sred[lid.x], sred[lid.x + st]); }
      workgroupBarrier();
      st = st / 2u;
    }
    let mx = sred[0];
    workgroupBarrier();
    var ls = 0.0;
    j = lid.x;
    loop {
      if (j >= t_end) { break; }
      let e = exp(scores[j] - mx);
      scores[j] = e;
      ls = ls + e;
      j = j + 128u;
    }
    sred[lid.x] = ls;
    workgroupBarrier();
    st = 64u;
    loop {
      if (st == 0u) { break; }
      if (lid.x < st) { sred[lid.x] = sred[lid.x] + sred[lid.x + st]; }
      workgroupBarrier();
      st = st / 2u;
    }
    let total = sred[0];
    if (lid.x < hd) {
      var acc = 0.0;
      var j = 0u;
      loop {
        if (j >= t_end) { break; }
        acc = acc + (scores[j] / total) * av[j * kv_dim + kv_base + lid.x];
        j = j + 1u;
      }
      ao[q_base + lid.x] = acc;
    }
    workgroupBarrier();
  }
}

// Batched rope / attention: workgroup y = row. Rows attend causally to earlier
// rows of the same batch (all rows are in the cache before attention runs).
@compute @workgroup_size(128)
fn qk_norm_rope_nr(@builtin(workgroup_id) wg: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>) {
  let head = wg.x;
  let hd = rp.head_dim;
  let half = hd / 2u;
  let row = wg.y;
  let base = (row * rp.heads + head) * hd;
  var sum = 0.0;
  var i = lid.x;
  loop {
    if (i >= hd) { break; }
    let v = rq[base + i];
    sum = sum + v * v;
    i = i + 128u;
  }
  red[lid.x] = sum;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { red[lid.x] = red[lid.x] + red[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let inv = 1.0 / sqrt(red[0] / f32(hd) + 1e-6);
  // HF rotate_half: pairs are (i, i + hd/2), frequency depends on i only.
  if (lid.x < half) {
    let a = rq[base + lid.x] * inv * rw[lid.x];
    let b = rq[base + lid.x + half] * inv * rw[lid.x + half];
    let freq = 1.0 / pow(rp.theta, f32(lid.x * 2u) / f32(hd));
    let angle = f32(rp.position + row) * freq;
    let c = cos(angle);
    let s = sin(angle);
    rq[base + lid.x] = a * c - b * s;
    rq[base + lid.x + half] = b * c + a * s;
  }
}

// All n rows at once: row r goes to cache slot position + r.
@compute @workgroup_size(128)
fn kv_write_nr(@builtin(workgroup_id) wg: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>) {
  var i = lid.x;
  loop {
    if (i >= kp.kv_dim) { break; }
    kv_cache[(kp.position + wg.x) * kp.kv_dim + i] = kv_new[wg.x * kp.kv_dim + i];
    i = i + 128u;
  }
}

@compute @workgroup_size(128)
fn attention_nr(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
  // One workgroup per QUERY head (11-21: was one per kv head looping over its
  // `group` query heads; with 4 kv heads a long prompt kept 4 workgroups busy).
  let kv_head = wg.x / ap.group;
  let g0 = wg.x % ap.group;
  let hd = ap.head_dim;
  let kv_dim = ap.kv_heads * hd;
  let row = wg.y;
  let t_end = ap.position + row + 1u;
  let scale = 1.0 / sqrt(f32(hd));
  let kv_base = kv_head * hd;

  for (var g = g0; g < g0 + 1u; g = g + 1u) {
    let q_base = (row * ap.kv_heads * ap.group + kv_head * ap.group + g) * hd;
    // scores[t] = q . k_t / sqrt(hd)
    var t = lid.x;
    loop {
      if (t >= t_end) { break; }
      var dot = 0.0;
      var d = 0u;
      loop {
        if (d >= hd) { break; }
        dot = dot + aq[q_base + d] * ak[t * kv_dim + kv_base + d];
        d = d + 1u;
      }
      scores[t] = dot * scale;
      t = t + 128u;
    }
    workgroupBarrier();
    // softmax with all 128 threads (11-21: thread 0 alone looped over every
    // earlier token while 127 waited; long chats got slower and slower)
    var lm = -3.4e38;
    var j = lid.x;
    loop {
      if (j >= t_end) { break; }
      lm = max(lm, scores[j]);
      j = j + 128u;
    }
    sred[lid.x] = lm;
    workgroupBarrier();
    var st = 64u;
    loop {
      if (st == 0u) { break; }
      if (lid.x < st) { sred[lid.x] = max(sred[lid.x], sred[lid.x + st]); }
      workgroupBarrier();
      st = st / 2u;
    }
    let mx = sred[0];
    workgroupBarrier();
    var ls = 0.0;
    j = lid.x;
    loop {
      if (j >= t_end) { break; }
      let e = exp(scores[j] - mx);
      scores[j] = e;
      ls = ls + e;
      j = j + 128u;
    }
    sred[lid.x] = ls;
    workgroupBarrier();
    st = 64u;
    loop {
      if (st == 0u) { break; }
      if (lid.x < st) { sred[lid.x] = sred[lid.x] + sred[lid.x + st]; }
      workgroupBarrier();
      st = st / 2u;
    }
    let total = sred[0];
    if (lid.x < hd) {
      var acc = 0.0;
      var j = 0u;
      loop {
        if (j >= t_end) { break; }
        acc = acc + (scores[j] / total) * av[j * kv_dim + kv_base + lid.x];
        j = j + 1u;
      }
      ao[q_base + lid.x] = acc;
    }
    workgroupBarrier();
  }
}

@group(0) @binding(0) var<storage, read> e_a: array<f32>;
@group(0) @binding(1) var<storage, read> e_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> e_y: array<f32>;

@compute @workgroup_size(128)
fn add_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
  e_y[gid.x] = e_a[gid.x] + e_b[gid.x];
}

@compute @workgroup_size(128)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = e_a[gid.x];
  let u = e_b[gid.x];
  e_y[gid.x] = (g / (1.0 + exp(-g))) * u;
}

// ---- mixture of experts (Qwen3-MoE) ----------------------------------------
// One token row at a time, all on the GPU (no read-back mid-slice):
//   moe_route   router logits for every expert, softmax, top-k, (renormalise)
//               -> sel_ids[k], sel_w[k]
//   moe_q4      the 4-bit matvec of ONE chosen expert per workgroup row-block;
//               workgroup y = slot, the expert id comes from sel_ids[slot]
//   moe_swiglu  act[s] = silu(gate[s]) * up[s] for every slot
//   moe_combine x = resid + sum_s sel_w[s] * down[s]
// 11-21: every MoE kernel takes a batch of rows (one prompt token each): workgroup
// y (route, swiglu, combine) or z (q4) is the row; xbatch / ybatch are the
// per-row strides of the input / output (floats). One row = the old behaviour.
struct MoeP { experts: u32, topk: u32, inter: u32, hidden: u32,
              rows_per_e: u32, cols: u32, xstride: u32, norm: u32,
              xbatch: u32, ybatch: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> rt_w: array<f32>;
@group(0) @binding(1) var<storage, read> rt_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> rt_sel: array<u32>;
@group(0) @binding(3) var<uniform> mpr: MoeP;
var<workgroup> rlog: array<f32, 256>;
@compute @workgroup_size(256)
fn moe_route(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let e = lid.x;
  let xo = wg.y * mpr.hidden;              // this row's input
  let so = wg.y * 2u * mpr.topk;           // this row's picks
  if (e < mpr.experts) {
    var acc = 0.0;
    let base = e * mpr.hidden;
    for (var i = 0u; i < mpr.hidden; i = i + 1u) { acc = acc + rt_w[base + i] * rt_x[xo + i]; }
    rlog[e] = acc;
  }
  workgroupBarrier();
  if (e == 0u) {
    var mx = -3.0e38;
    for (var j = 0u; j < mpr.experts; j = j + 1u) { mx = max(mx, rlog[j]); }
    var tot = 0.0;
    for (var j = 0u; j < mpr.experts; j = j + 1u) { rlog[j] = exp(rlog[j] - mx); tot = tot + rlog[j]; }
    var picked = 0.0;
    for (var s = 0u; s < mpr.topk; s = s + 1u) {
      var best = 0u;
      var bv = -1.0;
      for (var j = 0u; j < mpr.experts; j = j + 1u) {
        if (rlog[j] > bv) { bv = rlog[j]; best = j; }
      }
      rt_sel[so + s] = best;
      rt_sel[so + mpr.topk + s] = bitcast<u32>(bv / tot);
      picked = picked + bv / tot;
      rlog[best] = -2.0;                  // taken
    }
    if (mpr.norm == 1u) {
      for (var s = 0u; s < mpr.topk; s = s + 1u) {
        rt_sel[so + mpr.topk + s] = bitcast<u32>(bitcast<f32>(rt_sel[so + mpr.topk + s]) / picked);
      }
    }
  }
}

@group(0) @binding(0) var<storage, read> me_w: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> me_s: array<f32>;
@group(0) @binding(2) var<storage, read> me_x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> me_y: array<f32>;
@group(0) @binding(4) var<uniform> mpe: MoeP;
@group(0) @binding(5) var<storage, read> me_sel: array<u32>;
var<workgroup> mred: array<f32, 128>;
fn q4dot_m(p: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
  let lo = vec4<f32>(f32(p & 15u), f32((p >> 4u) & 15u), f32((p >> 8u) & 15u), f32((p >> 12u) & 15u)) - 8.0;
  let hi = vec4<f32>(f32((p >> 16u) & 15u), f32((p >> 20u) & 15u), f32((p >> 24u) & 15u), f32((p >> 28u) & 15u)) - 8.0;
  return dot(lo, a) + dot(hi, b);
}
@compute @workgroup_size(128)
fn moe_q4(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x / 32u;
  let t = lid.x % 32u;
  let slot = wg.y;
  let b = wg.z;                           // batch row (prompt token)
  let row = wg.x * 4u + r;                // row within the expert
  let e = me_sel[b * 2u * mpe.topk + slot];
  var acc = 0.0;
  if (row < mpe.rows_per_e) {
    let grow = e * mpe.rows_per_e + row;  // row in the layer's big matrix
    let n32 = mpe.cols >> 5u;
    let ngroups = mpe.cols >> 6u;
    let wbase = grow * n32;
    let sbase = grow * ngroups;
    let xb = (b * mpe.xbatch + slot * mpe.xstride) >> 2u;  // this row's, this slot's input
    var j = t;
    loop {
      if (j >= n32) { break; }
      let p = me_w[wbase + j];
      let xi = xb + j * 8u;
      let part = q4dot_m(p.x, me_x[xi], me_x[xi + 1u]) + q4dot_m(p.y, me_x[xi + 2u], me_x[xi + 3u])
               + q4dot_m(p.z, me_x[xi + 4u], me_x[xi + 5u]) + q4dot_m(p.w, me_x[xi + 6u], me_x[xi + 7u]);
      acc = acc + part * me_s[sbase + (j >> 1u)];
      j = j + 32u;
    }
  }
  mred[lid.x] = acc;
  workgroupBarrier();
  var stride = 16u;
  loop {
    if (stride == 0u) { break; }
    if (t < stride) { mred[lid.x] = mred[lid.x] + mred[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (t == 0u && row < mpe.rows_per_e) { me_y[b * mpe.ybatch + slot * mpe.rows_per_e + row] = mred[lid.x]; }
}

// 12-02 (measured live: the Mac read a prompt at ~12.5 ms a word, the same as one word alone, because
// moe_q4 reads an expert's weights once per word that picked it): grouped by expert, in two steps.
// moe_compact lists the experts this batch picked and, for each, the (word, slot) pairs that picked
// it (grp: [count, then per used expert: expert, first pair, pairs], then the pairs). moe_q4g runs
// one workgroup per used expert and reads each weight once for up to 8 of its pairs.
@group(0) @binding(0) var<storage, read> gc_sel: array<u32>;
@group(0) @binding(1) var<storage, read_write> gc_grp: array<u32>;
@group(0) @binding(2) var<uniform> mgc: MoeP;
var<workgroup> gccount: array<u32, 256>;
var<workgroup> gcstart: array<u32, 256>;
@compute @workgroup_size(256)
fn moe_compact(@builtin(local_invocation_id) lid: vec3<u32>) {
  // one thread per expert counts who picked it; thread 0 lays the lists out; each thread writes its own
  let total = mgc._p0 * mgc.topk;
  let pairs0 = 1u + 3u * mgc.experts;
  let e = lid.x;
  var c = 0u;
  if (e < mgc.experts) {
    for (var i = 0u; i < total; i = i + 1u) { if (gc_sel[(i / mgc.topk) * 2u * mgc.topk + (i % mgc.topk)] == e) { c = c + 1u; } }
  }
  gccount[e] = c;
  workgroupBarrier();
  if (e == 0u) {
    var used = 0u;
    var at = 0u;
    for (var x = 0u; x < mgc.experts; x = x + 1u) {
      gcstart[x] = at;
      if (gccount[x] > 0u) { gc_grp[1u + used * 3u] = x; gc_grp[2u + used * 3u] = at; gc_grp[3u + used * 3u] = gccount[x]; used = used + 1u; at = at + gccount[x]; }
    }
    gc_grp[0] = used;
  }
  workgroupBarrier();
  if (e < mgc.experts && c > 0u) {
    var w = gcstart[e];
    for (var i = 0u; i < total; i = i + 1u) { if (gc_sel[(i / mgc.topk) * 2u * mgc.topk + (i % mgc.topk)] == e) { gc_grp[pairs0 + w] = i; w = w + 1u; } }
  }
}
@group(0) @binding(6) var<storage, read> me_grp: array<u32>;
var<workgroup> gred: array<f32, 1024>;
var<workgroup> gcnt: u32;
@compute @workgroup_size(128)
fn moe_q4g(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x / 32u;
  let t = lid.x % 32u;
  let u = wg.y;
  // how many pairs this workgroup's expert has (0 past the experts picked), read once for all threads
  if (lid.x == 0u) { gcnt = select(0u, me_grp[3u + u * 3u], u < me_grp[0]); }
  let cnt = workgroupUniformLoad(&gcnt);
  if (cnt == 0u) { return; }
  let e = me_grp[1u + u * 3u];
  let p0 = 1u + 3u * mpe.experts + me_grp[2u + u * 3u];
  let row = wg.x * 4u + r;
  let n32 = mpe.cols >> 5u;
  let ngroups = mpe.cols >> 6u;
  let grow = e * mpe.rows_per_e + row;
  let wbase = grow * n32;
  let sbase = grow * ngroups;
  for (var c0 = 0u; c0 < cnt; c0 = c0 + 8u) {
    let m = min(8u, cnt - c0);
    var acc = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var xb = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    for (var k = 0u; k < m; k = k + 1u) {
      let i = me_grp[p0 + c0 + k];
      xb[k] = ((i / mpe.topk) * mpe.xbatch + (i % mpe.topk) * mpe.xstride) >> 2u;
    }
    if (row < mpe.rows_per_e) {
      var j = t;
      loop {
        if (j >= n32) { break; }
        let p = me_w[wbase + j];
        let sc = me_s[sbase + (j >> 1u)];
        for (var k = 0u; k < m; k = k + 1u) {
          let xi = xb[k] + j * 8u;
          let part = q4dot_m(p.x, me_x[xi], me_x[xi + 1u]) + q4dot_m(p.y, me_x[xi + 2u], me_x[xi + 3u])
                   + q4dot_m(p.z, me_x[xi + 4u], me_x[xi + 5u]) + q4dot_m(p.w, me_x[xi + 6u], me_x[xi + 7u]);
          acc[k] = acc[k] + part * sc;
        }
        j = j + 32u;
      }
    }
    for (var k = 0u; k < 8u; k = k + 1u) { gred[k * 128u + lid.x] = acc[k]; }
    workgroupBarrier();
    var stride = 16u;
    loop {
      if (stride == 0u) { break; }
      if (t < stride) { for (var k = 0u; k < 8u; k = k + 1u) { gred[k * 128u + lid.x] = gred[k * 128u + lid.x] + gred[k * 128u + lid.x + stride]; } }
      workgroupBarrier();
      stride = stride / 2u;
    }
    if (t == 0u && row < mpe.rows_per_e) {
      for (var k = 0u; k < m; k = k + 1u) {
        let i = me_grp[p0 + c0 + k];
        me_y[(i / mpe.topk) * mpe.ybatch + (i % mpe.topk) * mpe.rows_per_e + row] = gred[k * 128u + lid.x];
      }
    }
    workgroupBarrier();
  }
}

@group(0) @binding(0) var<storage, read> ms_gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> ms_act: array<f32>;
@group(0) @binding(2) var<uniform> mps: MoeP;
@compute @workgroup_size(128)
fn moe_swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let b = gid.y;
  if (i >= mps.topk * mps.inter) { return; }
  let s = i / mps.inter;
  let j = i % mps.inter;
  let gb = b * mps.topk * 2u * mps.inter;
  let g = ms_gu[gb + s * 2u * mps.inter + j];
  let u = ms_gu[gb + s * 2u * mps.inter + mps.inter + j];
  ms_act[b * mps.topk * mps.inter + i] = (g / (1.0 + exp(-g))) * u;
}

@group(0) @binding(0) var<storage, read> mc_res: array<f32>;
@group(0) @binding(1) var<storage, read> mc_d: array<f32>;
@group(0) @binding(2) var<storage, read> mc_sel: array<u32>;
@group(0) @binding(3) var<storage, read_write> mc_out: array<f32>;
@group(0) @binding(4) var<uniform> mpc: MoeP;
@compute @workgroup_size(128)
fn moe_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let b = gid.y;
  if (i >= mpc.hidden) { return; }
  var acc = mc_res[b * mpc.hidden + i];
  for (var s = 0u; s < mpc.topk; s = s + 1u) {
    acc = acc + bitcast<f32>(mc_sel[b * 2u * mpc.topk + mpc.topk + s]) * mc_d[(b * mpc.topk + s) * mpc.hidden + i];
  }
  mc_out[b * mpc.hidden + i] = acc;
}

// ---- Scout on a device (11-21): the model's edges ------------------------
// embed_q4: row `row` of the int4 token-embedding table -> sc_ex (f32, `cols`).
// Same packing as every Q4 matrix: a little-endian u32 holds 8 weights in
// nibble order, stored +8; one f32 scale per 64 weights.
struct ScEmbedP { row: u32, cols: u32, _e0: u32, _e1: u32 };
@group(0) @binding(0) var<storage, read> sc_ew: array<u32>;
@group(0) @binding(1) var<storage, read> sc_es: array<f32>;
@group(0) @binding(2) var<storage, read_write> sc_ex: array<f32>;
@group(0) @binding(3) var<uniform> sc_ep: ScEmbedP;
@compute @workgroup_size(64)
fn embed_q4(@builtin(global_invocation_id) g: vec3<u32>) {
  let word = g.x;
  let wpr = sc_ep.cols / 8u;
  if (word >= wpr) { return; }
  let p = sc_ew[sc_ep.row * wpr + word];
  let sc = sc_es[sc_ep.row * (sc_ep.cols / 64u) + (word * 8u) / 64u];
  for (var k = 0u; k < 8u; k = k + 1u) {
    sc_ex[word * 8u + k] = (f32((p >> (4u * k)) & 15u) - 8.0) * sc;
  }
}
// argmax_k: index of the largest of n logits (lowest index on ties, like
// torch.argmax), so only 4 bytes come back to the page per word.
struct ScArgP { n: u32, _a0: u32, _a1: u32, _a2: u32 };
@group(0) @binding(0) var<storage, read> sc_av: array<f32>;
@group(0) @binding(1) var<storage, read_write> sc_aout: array<u32>;
@group(0) @binding(2) var<uniform> sc_apm: ScArgP;
var<workgroup> sc_amax: array<f32, 256>;
var<workgroup> sc_aidx: array<u32, 256>;
@compute @workgroup_size(256)
fn argmax_k(@builtin(local_invocation_id) lid: vec3<u32>) {
  var best = -3.4e38;
  var bi = 0u;
  var i = lid.x;
  loop {
    if (i >= sc_apm.n) { break; }
    let v = sc_av[i];
    if (v > best) { best = v; bi = i; }
    i = i + 256u;
  }
  sc_amax[lid.x] = best; sc_aidx[lid.x] = bi;
  workgroupBarrier();
  var s = 128u;
  loop {
    if (s == 0u) { break; }
    if (lid.x < s) {
      let o = lid.x + s;
      if (sc_amax[o] > sc_amax[lid.x] || (sc_amax[o] == sc_amax[lid.x] && sc_aidx[o] < sc_aidx[lid.x])) {
        sc_amax[lid.x] = sc_amax[o]; sc_aidx[lid.x] = sc_aidx[o];
      }
    }
    workgroupBarrier();
    s = s / 2u;
  }
  if (lid.x == 0u) { sc_aout[0] = sc_aidx[0]; }
}
"""

ENGINE_JS = r"""
// 11-26 (measured in real Chrome): a background tab keeps full GPU speed (9.0 vs 9.2 ms)
// but a timer step takes ~690 ms instead of 3. Work never waits on timers to yield:
// a message to itself is not throttled.
function yieldNow() {
  return new Promise((r) => {
    if (typeof MessageChannel === 'undefined') return setTimeout(r, 0);
    const c = new MessageChannel();
    c.port1.onmessage = () => { c.port1.close(); r(); };
    c.port2.postMessage(0);
  });
}

const NOSLEEP_MP4 = "data:video/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAXHbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAB9AAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwAAAmB0cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAB9AAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAEAAAABAAAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAAAfQAAAAAAABAAAAAAHYbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAgABVxAAAAAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABg21pbmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAAUNzdGJsAAAAv3N0c2QAAAAAAAAAAQAAAK9hdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAEAAQABIAAAASAAAAAAAAAABFUxhdmM2Mi4yOC4xMDIgbGlieDI2NAAAAAAAAAAAAAAAGP//AAAANWF2Y0MBZAAK/+EAGGdkAAqs2UQmwEQAAAMABAAAAwAIPEiWWAEABmjr48TITP34+AAAAAAQcGFzcAAAAAEAAAABAAAAFGJ0cnQAAAAAAAALqAAAAAAAAAAYc3R0cwAAAAAAAAABAAAAAgAAQAAAAAAUc3RzcwAAAAAAAAABAAAAAQAAABxzdHNjAAAAAAAAAAEAAAABAAAAAQAAAAEAAAAcc3RzegAAAAAAAAAAAAAAAgAAAtoAAAAQAAAAGHN0Y28AAAAAAAAAAgAABgwAAAkGAAACkXRyYWsAAABcdGtoZAAAAAMAAAAAAAAAAAAAAAIAAAAAAAAH0AAAAAAAAAAAAAAAAQEAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAACRlZHRzAAAAHGVsc3QAAAAAAAAAAQAAB9AAAAQAAAEAAAAAAgltZGlhAAAAIG1kaGQAAAAAAAAAAAAAAAAAAB9AAABCgFXEAAAAAAAtaGRscgAAAAAAAAAAc291bgAAAAAAAAAAAAAAAFNvdW5kSGFuZGxlcgAAAAG0bWluZgAAABBzbWhkAAAAAAAAAAAAAAAkZGluZgAAABxkcmVmAAAAAAAAAAEAAAAMdXJsIAAAAAEAAAF4c3RibAAAAH5zdHNkAAAAAAAAAAEAAABubXA0YQAAAAAAAAABAAAAAAAAAAAAAQAQAAAAAB9AAAAAAAA2ZXNkcwAAAAADgICAJQACAASAgIAXQBUAAAAAAB9AAAABPwWAgIAFFYhW5QAGgICAAQIAAAAUYnRydAAAAAAAAB9AAAABPwAAACBzdHRzAAAAAAAAAAIAAAAQAAAEAAAAAAEAAAKAAAAAKHN0c2MAAAAAAAAAAgAAAAEAAAABAAAAAQAAAAIAAAAIAAAAAQAAAFhzdHN6AAAAAAAAAAAAAAARAAAAFQAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAcc3RjbwAAAAAAAAADAAAF9wAACOYAAAkWAAAAGnNncGQBAAAAcm9sbAAAAAIAAAAB//8AAAAcc2JncAAAAAByb2xsAAAAAQAAABEAAAABAAAAYnVkdGEAAABabWV0YQAAAAAAAAAhaGRscgAAAAAAAAAAbWRpcmFwcGwAAAAAAAAAAAAAAAAtaWxzdAAAACWpdG9vAAAAHWRhdGEAAAABAAAAAExhdmY2Mi4xMi4xMDIAAAAIZnJlZQAAA0dtZGF03gIATGF2YzYyLjI4LjEwMgACMEAOAAACrwYF//+r3EXpvebZSLeWLNgg2SPu73gyNjQgLSBjb3JlIDE2NSByMzIyMiBiMzU2MDVhIC0gSC4yNjQvTVBFRy00IEFWQyBjb2RlYyAtIENvcHlsZWZ0IDIwMDMtMjAyNSAtIGh0dHA6Ly93d3cudmlkZW9sYW4ub3JnL3gyNjQuaHRtbCAtIG9wdGlvbnM6IGNhYmFjPTEgcmVmPTMgZGVibG9jaz0xOi0zOi0zIGFuYWx5c2U9MHgzOjB4MTEzIG1lPWhleCBzdWJtZT03IHBzeT0xIHBzeV9yZD0yLjAwOjAuNzAgbWl4ZWRfcmVmPTEgbWVfcmFuZ2U9MTYgY2hyb21hX21lPTEgdHJlbGxpcz0xIDh4OGRjdD0xIGNxbT0wIGRlYWR6b25lPTIxLDExIGZhc3RfcHNraXA9MSBjaHJvbWFfcXBfb2Zmc2V0PS00IHRocmVhZHM9MiBsb29rYWhlYWRfdGhyZWFkcz0xIHNsaWNlZF90aHJlYWRzPTAgbnI9MCBkZWNpbWF0ZT0xIGludGVybGFjZWQ9MCBibHVyYXlfY29tcGF0PTAgY29uc3RyYWluZWRfaW50cmE9MCBiZnJhbWVzPTMgYl9weXJhbWlkPTIgYl9hZGFwdD0xIGJfYmlhcz0wIGRpcmVjdD0xIHdlaWdodGI9MSBvcGVuX2dvcD0wIHdlaWdodHA9MiBrZXlpbnQ9MjUwIGtleWludF9taW49MSBzY2VuZWN1dD00MCBpbnRyYV9yZWZyZXNoPTAgcmNfbG9va2FoZWFkPTQwIHJjPWNyZiBtYnRyZWU9MSBjcmY9MjMuMCBxY29tcD0wLjYwIHFwbWluPTAgcXBtYXg9NjkgcXBzdGVwPTQgaXBfcmF0aW89MS40MCBhcT0xOjEuMjAAgAAAACNliIQAF85//vfUt8yy7gcitguo96KcjIHuDBlRonyBvXtGzQEYIAcBGCAHARggBwEYIAcBGCAHARggBwEYIAcBGCAHAAAADEGaIWxBfOf+2qajQAEYIAcBGCAHARggBwEYIAcBGCAHARggBwEYIAcBGCAH";
// Load a layer range ONE LAYER AT A TIME: every layer is its own saved slice,
// so a device moved from layers 6-10 to 4-10 reuses 6-9 and downloads only 4-5
// (11-17: each range change re-downloaded everything; the Mac mini's 1.1 GB
// took 8 minutes), and a dropped download restarts at its layer, not at zero.
// 12-01: a conversation's memory dropped to make room for another (more conversations than
// this device keeps): an answer still writing in it would come out as garbage. Kept for the
// device's diagnostics and tests.
function noteEvict(gone, forId, kvSets) {
  if (gone === 'chat' || gone === 'probe') return;
  const e = { gone, for: forId, kept: [...kvSets.keys()], t: Date.now() };
  const list = (globalThis.NDC_EVICTED = globalThis.NDC_EVICTED || []); list.push(e); if (list.length > 50) list.shift();
}
async function loadLayers(shardUrl, opts = {}) {
  const u = new URL(shardUrl, typeof location !== 'undefined' && location.href ? location.href : 'http://host/');
  const start = +u.searchParams.get('start'), end = +u.searchParams.get('end');
  const base = shardUrl.split('?')[0];
  // keep every other parameter (e.g. ?model= for Scout's small model): 11-21 the
  // per-layer URLs dropped it and a device was handed the crew model's slices
  const extra = new URLSearchParams(u.search); extra.delete('start'); extra.delete('end'); extra.delete('meta');
  const tail = extra.toString() ? '&' + extra.toString() : '';
  const urls = [];
  for (let l = start; l < end; l++) urls.push(`${base}?start=${l}&end=${l + 1}${tail}`);
  const init = opts.signal ? { signal: opts.signal } : undefined;
  // each layer's description is asked for right before that layer downloads, not
  // all up front: describing a layer makes the host cut it, and 11-21 asking for all
  // 35 layers of a 30B at once made the host cut them all in memory together
  // (the Mac ran out and the request timed out at Cloudflare, HTTP 524)
  const metaOf = (x) => fetch(x + '&meta=1', init).then((r) => {
    if (!r.ok) throw new Error('shard manifest: HTTP ' + r.status);
    return r.json();
  });
  let total = 0, done = 0, merged = null;
  for (let i = 0; i < urls.length; i++) {
    // one layer at a time: each is proven (opts.onLayerDone) before the next downloads
    if (opts.onLayerStart) await opts.onLayerStart(start + i);
    const meta = await metaOf(urls[i]);
    if (!total) total = meta.bytes * urls.length;            // estimate, refined as layers arrive
    const { manifest } = await loadSlice(urls[i], { ...opts, manifest: meta,
      onProgress: opts.onProgress ? (got, _t, saved) => opts.onProgress(done + got, Math.max(total, done + got), saved) : null });
    if (opts.onLayerDone) await opts.onLayerDone(start + i, manifest, i + 1, urls.length);
    done += manifest.bytes;
    total = Math.round(done + (urls.length - i - 1) * (done / (i + 1)));
    merged = merged
      ? { ...merged, end: manifest.end, layers: merged.layers + manifest.layers,
          tensors: merged.tensors.concat(manifest.tensors), bytes: merged.bytes + manifest.bytes }
      : { ...manifest };
  }
  if (opts.onProgress) opts.onProgress(total, total);
  return { manifest: merged };
}

// 11-26 (Butch: "yes build it, check first"): layers straight from Hugging Face. The
// model's public int4 files are byte for byte our layout (weights copied, bf16 scales and
// norms widened to f32), so a slice built from them has the host's SHA-256 exactly. A
// recipe per layer (/hub/<model>/<layer>.json, from mesh/hubrecipe.py) says which byte
// ranges to fetch and how to lay them out. The host's upload stops being the limit; any
// trouble (no recipe, blocked, checksum) falls back to the host.
const HUB_BASE = 'https://huggingface.co';
// measured download speed per source (MB/s, smoothed) and Hugging Face's pause after refusing
function srcRates() {
  try { return { hub: 30, seed: 3, ...JSON.parse(localStorage.getItem('qm_src_rate') || '{}') }; } catch (e) { return { hub: 30, seed: 3 }; }
}
function noteRate(source, bytes, ms) {
  const k = source === 'hub' ? 'hub' : String(source).startsWith('seed') ? 'seed' : null;
  if (!k || !(ms > 0) || bytes < 4e6) return;
  try { const r = srcRates(); r[k] = +(0.5 * r[k] + 0.5 * (bytes / 1e6) / (ms / 1000)).toFixed(2); localStorage.setItem('qm_src_rate', JSON.stringify(r)); } catch (e) {}
}
function hubCoolUntil() { try { return +localStorage.getItem('qm_hub_cool') || 0; } catch (e) { return 0; } }
function coolHub() { try { localStorage.setItem('qm_hub_cool', String(Date.now() + 10 * 60000)); } catch (e) {} }

export async function hubStream(manifest, opts = {}) {
  if (opts.noHub) return null;
  try { if (localStorage.getItem('qm_nohub')) return null; } catch (e) {}
  const recipes = [];
  for (let L = manifest.start; L < manifest.end; L++) {
    const r = await fetch(`/hub/${encodeURIComponent(manifest.model)}/${L}.json`, opts.signal ? { signal: opts.signal } : undefined);
    if (!r.ok) return null;
    recipes.push(await r.json());
  }
  const sig = opts.signal;
  let i = 0;
  return new ReadableStream({
    async pull(ctrl) {
      if (i >= recipes.length) { ctrl.close(); return; }
      const rec = recipes[i++];
      const src = new Uint8Array(rec.download_bytes);
      let pos = 0;
      for (const [fi, a, b] of rec.ranges) {
        const url = `${HUB_BASE}/${rec.repo}/resolve/${rec.rev}/${rec.files[fi]}`;
        // no referrer: Hugging Face refuses downloads that name a workers.dev page (11-26)
        const resp = await fetch(url, { headers: { Range: `bytes=${a}-${b - 1}` }, referrerPolicy: 'no-referrer', signal: sig });
        if (resp.status !== 206) throw new Error('Hugging Face: HTTP ' + resp.status);
        const rd = resp.body.getReader();
        for (;;) {
          const { done, value } = await rd.read();
          if (done) break;
          if (pos + value.byteLength > src.byteLength) throw new Error('Hugging Face sent more than asked');
          src.set(value, pos); pos += value.byteLength;
        }
      }
      if (pos !== rec.download_bytes) throw new Error('Hugging Face download short: ' + pos + ' of ' + rec.download_bytes);
      for (const [op, off, n, rep] of rec.ops) {
        if (op === 0) { ctrl.enqueue(src.slice(off, off + n)); continue; }
        const dv = new DataView(src.buffer, off, n * 2);
        const out = new Uint32Array(n * rep);
        let j = 0;
        for (let k = 0; k < n; k++) { const v = dv.getUint16(2 * k, true) << 16; for (let r = 0; r < rep; r++) out[j++] = v; }
        ctrl.enqueue(new Uint8Array(out.buffer));
      }
    },
  });
}

// Download (or take from this device's saved copy) one slice and check it
// against the manifest's SHA-256. Shared by the GPU and CPU engines.
// Incremental SHA-256 in plain JS. WebCrypto can only hash a whole buffer and
// copies it first, which put a second full copy of the slice in memory at the
// worst moment (8B slices: iPhone pages and the Mac mini tab were killed).
const SHA_K = new Uint32Array([
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2]);
export function sha256Stream() {
  const H = new Uint32Array([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                             0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]);
  const W = new Uint32Array(64), tail = new Uint8Array(64);
  let tailLen = 0, length = 0;
  function block(buf, off) {
    for (let i = 0; i < 16; i++) {
      const j = off + i * 4;
      W[i] = (buf[j] << 24) | (buf[j + 1] << 16) | (buf[j + 2] << 8) | buf[j + 3];
    }
    for (let i = 16; i < 64; i++) {
      const w15 = W[i - 15], w2 = W[i - 2];
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
    }
    let a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const t1 = (h + S1 + ((e & f) ^ (~e & g)) + SHA_K[i] + W[i]) | 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const t2 = (S0 + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
  }
  return {
    update(u8) {
      let i = 0;
      length += u8.length;
      if (tailLen) {
        while (tailLen < 64 && i < u8.length) tail[tailLen++] = u8[i++];
        if (tailLen < 64) return;
        block(tail, 0); tailLen = 0;
      }
      for (; i + 64 <= u8.length; i += 64) block(u8, i);
      while (i < u8.length) tail[tailLen++] = u8[i++];
    },
    hex() {
      const bits = length * 8;
      const pad = new Uint8Array(((tailLen < 56) ? 64 : 128) - tailLen);
      pad[0] = 0x80;
      const dv = new DataView(pad.buffer);
      dv.setUint32(pad.length - 8, Math.floor(bits / 4294967296));
      dv.setUint32(pad.length - 4, bits >>> 0);
      this.update(pad);
      return Array.from(H).map((x) => x.toString(16).padStart(8, '0')).join('');
    },
  };
}

// Read a response body, hashing as it arrives. With `regions` (sorted
// [{start, end, put}] byte ranges of the slice) each range is handed to its
// `put` as soon as it has fully arrived and its bytes are then dropped, so the
// page never holds the whole slice: GPU engines upload tensor by tensor and the
// peak is one tensor (<= 50 MB for 8B) instead of the slice. Without regions the
// whole slice comes back in one buffer (the CPU engine computes from it).
async function readBody(body, total, onProgress, regions) {
  const reader = body.getReader();
  const hash = sha256Stream();
  const bytes = regions ? null : new Uint8Array(total);
  const chunks = [];
  let chunkStart = 0, received = 0, sinceYield = 0, ri = 0;
  const gather = (s, e) => {
    const out = new Uint8Array(e - s);
    let pos = chunkStart;
    for (const c of chunks) {
      const cs = pos, ce = pos + c.byteLength;
      pos = ce;
      if (ce <= s) continue;
      if (cs >= e) break;
      const a = Math.max(s, cs), b = Math.min(e, ce);
      out.set(c.subarray(a - cs, b - cs), a - s);
    }
    return out;
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.byteLength > total) throw new Error('shard larger than its manifest says');
    hash.update(value);
    if (bytes) bytes.set(value, received); else chunks.push(value);
    received += value.byteLength;
    sinceYield += value.byteLength;
    if (regions) {
      while (ri < regions.length && regions[ri].end <= received) {
        const r = regions[ri++];
        await r.put(gather(r.start, r.end));
      }
      const keep = ri < regions.length ? regions[ri].start : received;
      while (chunks.length && chunkStart + chunks[0].byteLength <= keep) {
        chunkStart += chunks[0].byteLength;
        chunks.shift();
      }
    }
    if (onProgress) onProgress(received, total);
    // hashing is CPU work: let the page answer pings and send keepalives
    if (sinceYield > 32e6) { sinceYield = 0; await yieldNow(); }
  }
  if (received !== total) throw new Error('shard truncated: ' + received + ' of ' + total + ' bytes');
  return { bytes, sha: hash.hex() };
}

// Download (or take from this device's saved copy) one slice and check it
// against the manifest's SHA-256. Shared by the GPU and CPU engines. The page
// holds the slice ONCE: hashed while it streams in, saved to storage from a tee
// of the download (not from a copy).
async function loadSlice(shardUrl, opts = {}) {
  const tLoad = performance.now();
  const settled = (pr, ms) => Promise.race([pr, new Promise((r) => setTimeout(() => r(false), ms))]);
  let manifest = opts.manifest;
  if (!manifest) {
    const metaUrl = shardUrl + (shardUrl.includes('?') ? '&' : '?') + 'meta=1';
    const metaResp = await fetch(metaUrl, opts.signal ? { signal: opts.signal } : undefined);
    if (!metaResp.ok) throw new Error('shard manifest: HTTP ' + metaResp.status);
    manifest = await metaResp.json();
  }
  const total = manifest.bytes;
  const CACHE = 'qwenmesh-shards-v1';   // old name kept on purpose: renaming it makes every device re-download its layers
  // Remember when each saved slice was last used; the worker page deletes
  // slices unused for a day (see pruneOldSlices in the page).
  const markUsed = (key) => {
    try {
      const used = JSON.parse(localStorage.getItem('qm_used') || '{}');
      used[key] = Date.now();
      localStorage.setItem('qm_used', JSON.stringify(used));
    } catch (e) { /* storage blocked: slices then only age out by the 3-slice cap */ }
  };
  const cacheKey = `/shard-cache/${encodeURIComponent(manifest.model)}/` +
                   `${manifest.start}-${manifest.end}/${manifest.sha256}`;
  const say = opts.onStatus || (() => {});
  let cache = null;
  try { cache = await caches.open(CACHE); } catch (e) { cache = null; }
  if (cache) {
    try {
      const hit = await cache.match(cacheKey);
      if (hit) {
        say('checking saved layers…', 'muted');
        const got = await readBody(hit.body, total, null,
                                   opts.regionsFor ? opts.regionsFor(manifest) : null);
        if (got.sha === manifest.sha256) {
          markUsed(cacheKey);
          say(`using saved layers (${(total / 1e6).toFixed(0)} MB, checksum ok)`, 'ok');
          reportDiag(`layers: saved copy, ${(total / 1e6).toFixed(0)} MB, checksum ok, ${(performance.now() - tLoad).toFixed(0)} ms`);
          if (opts.onProgress) opts.onProgress(total, total, true);   // true: from the saved copy, not the network
          if (opts.onPiece) opts.onPiece('saved', total);
          return { manifest, bytes: got.bytes };
        }
        await cache.delete(cacheKey);
        say('saved layers failed the checksum; downloading again', 'bad');
      }
    } catch (e) {
      try { await cache.delete(cacheKey); } catch (e2) {}
    }
  }
  // 11-25 (Decision #180): a device that carries no layers may hold this piece and
  // hand it over directly (WebRTC). The SHA-256 below still checks every byte, so a
  // bad copy costs time, never correctness; any trouble falls back to the host.
  let body = null, source = 'host';
  // 11-29 (Butch: "if Hugging Face is fastest, do that first, otherwise something else"): the
  // fastest source this device has measured goes first (Hugging Face or a friend's device that
  // keeps this piece); Hugging Face refusing (live: HTTP 429) skips it for 10 minutes; any source
  // that fails mid-way hands over to the next, the site's copy last
  const rates = srcRates(), hubCool = Date.now() < hubCoolUntil();
  const order = [];
  if (!opts.noHub && !hubCool) order.push('hub');
  if (opts.fromSeeds) { if (rates.seed > rates.hub || hubCool) order.unshift('seed'); else order.push('seed'); }
  for (const src of order) {
    if (body) break;
    try {
      if (src === 'hub') {
        const hub = await hubStream(manifest, opts);
        if (hub) { body = hub; source = 'hub'; say('downloading layers from Hugging Face', 'muted'); }
      } else {
        const got = await opts.fromSeeds(manifest, cacheKey);
        if (got) { body = got.stream; source = 'seed:' + got.name; say(`downloading layers from a friend’s device (${got.name})`, 'muted'); }
      }
    } catch (e) { if (src === 'hub' && /429|Too Many/i.test(String(e && e.message))) coolHub(); body = null; }
  }
  const fromHost = async (why) => {
    if (source === 'hub' && /429|Too Many/i.test(why)) coolHub();
    const next = source === 'hub' ? { noHub: true } : source.startsWith('seed') ? { fromSeeds: null } : { noHub: true, fromSeeds: null };
    const left = (source === 'hub' && opts.fromSeeds) || (source.startsWith('seed') && !opts.noHub && Date.now() >= hubCoolUntil());
    say(`the ${source === 'hub' ? 'Hugging Face' : "helper's"} copy failed (${why}); trying ${left ? 'the next source' : 'the site'}`, 'muted');
    reportDiag(`${source} copy failed: ${why}; ${left ? 'next source' : 'the site'} instead`);
    return loadSlice(shardUrl, { ...opts, manifest, ...(left ? next : { fromSeeds: null, noHub: true }) });
  };
  if (!body) {
    const resp = await fetch(shardUrl, opts.signal ? { signal: opts.signal } : undefined);
    if (!resp.ok) throw new Error('shard download: HTTP ' + resp.status);
    body = resp.body;
  }
  let saving = null;
  // Save only when it can work. The save runs off a tee of the download, and if
  // it fails mid-way the tee keeps buffering everything for it: on 11-17 an
  // iPad with full storage ("internal error") ended up holding the slice twice
  // and was killed right after its download. So: skip saving when storage looks
  // short, and on a device where a save ever failed.
  // A failed save pauses saving on this device for 6 hours, not forever.
  let noSave = false;
  try { noSave = Date.now() - (+localStorage.getItem('qm_nosave') || 0) < 6 * 3600e3; } catch (e) {}
  if (cache && !noSave) {
    try {
      // Safari gives a site ~1 GB: make room by deleting the least recently
      // used saved layers (never ones used since this page opened)
      const freeNow = async () => {
        const est = navigator.storage && navigator.storage.estimate
          ? await settled(navigator.storage.estimate(), 3000) : null;
        return est && est.quota ? est.quota - (est.usage || 0) : Infinity;
      };
      let free = await freeNow();
      if (free < total * 1.3) {
        let used = {};
        try { used = JSON.parse(localStorage.getItem('qm_used') || '{}'); } catch (e) {}
        const opened = Date.now() - performance.now();
        const age = (k) => used[new URL(k.url).pathname] || 0;
        const old = ((await settled(cache.keys(), 5000)) || [])
          .filter((k) => age(k) < opened).sort((a, b) => age(a) - age(b));
        while (old.length && free < total * 1.3) {
          await settled(cache.delete(old.shift()), 5000);
          free = await freeNow();
        }
      }
      if (free < total * 1.3) {
        noSave = true;
        reportDiag(`not saving layers: ${((free / 1e6) | 0)} MB of storage free`);
      }
    } catch (e) {}
  }
  if (cache && !noSave) {
    try {
      // Keep the newest few slices (a device can be handed a different layer
      // range after a restart); drop the oldest so storage stays bounded.
      const [mine, toCache] = body.tee();
      body = mine;
      saving = cache.put(cacheKey, new Response(toCache,
        { headers: { 'Content-Type': 'application/octet-stream' } }))
        .then(() => { capSaved(say); return true; }, (e) => {
          say('could not save layers on this device: ' + e.message + ' (will not try again)', 'muted');
          try { localStorage.setItem('qm_nosave', String(Date.now())); } catch (e2) {}
          return false;
        });
    } catch (e) { saving = null; }
  }
  // Saving is only a convenience for next time: never wait on it for long.
  // 11-17: on an iPad the save failed ("internal error") and its promise never
  // settled, so the page waited forever while still sending progress frames.
  let got;
  try {
    got = await readBody(body, total, opts.onProgress,
                         opts.regionsFor ? opts.regionsFor(manifest) : null);
  } catch (e) {
    if (cache) { try { await settled(saving, 5000); await settled(cache.delete(cacheKey), 5000); } catch (e2) {} }
    if (source !== 'host' && !(opts.signal && opts.signal.aborted)) return fromHost(e.message);
    throw e;
  }
  if (got.sha !== manifest.sha256) {
    if (cache) { try { await settled(saving, 5000); await settled(cache.delete(cacheKey), 5000); } catch (e2) {} }
    if (source !== 'host') return fromHost('checksum');
    throw new Error('downloaded layers failed the checksum');
  }
  if (opts.onPiece) opts.onPiece(source, total);
  noteRate(source, total, performance.now() - tLoad);
  reportDiag(`layers: downloaded ${(total / 1e6).toFixed(0)} MB from ${source} + checksum in ${(performance.now() - tLoad).toFixed(0)} ms`);
  const saved = saving ? await settled(saving, 20000) : false;
  if (saved) { markUsed(cacheKey); say('layers saved on this device for next time', 'ok'); }
  else if (saving) { reportDiag('layers not saved on this device (save failed or hung); continuing'); }
  if (opts.onProgress) opts.onProgress(total, total);
  return { manifest, bytes: got.bytes };
}

// Generated Q4 matvec: R rows per workgroup, WG threads; each thread loads a
// 32-weight slice of x ONCE and reuses it across all R rows (the current
// kernel re-reads x for every row: 8x more x traffic than weight traffic).
function genQ4(R, WG, V = 1) {
  const L = [];
  L.push(`struct MatvecParams { rows: u32, cols: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> w8: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> yout: array<f32>;
@group(0) @binding(4) var<uniform> mp: MatvecParams;
var<workgroup> red: array<f32, ${R * WG}>;
fn q4dot(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
  let lo = vec4<f32>(f32(w & 15u), f32((w >> 4u) & 15u), f32((w >> 8u) & 15u), f32((w >> 12u) & 15u)) - 8.0;
  let hi = vec4<f32>(f32((w >> 16u) & 15u), f32((w >> 20u) & 15u), f32((w >> 24u) & 15u), f32((w >> 28u) & 15u)) - 8.0;
  return dot(lo, a) + dot(hi, b);
}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let row0 = wg.x * ${R}u;
  let n32 = mp.cols >> 5u;
  let ng = mp.cols >> 6u;
  let last = mp.rows - 1u;`);
  for (let r = 0; r < R; r++) L.push(`  var a${r} = 0.0; let wb${r} = min(row0 + ${r}u, last) * n32; let sb${r} = min(row0 + ${r}u, last) * ng;`);
  if (V === 1) {
  L.push(`  var j = t;
    loop {
      if (j >= n32) { break; }
      let xi = j * 8u;
      let x0 = xin[xi]; let x1 = xin[xi + 1u]; let x2 = xin[xi + 2u]; let x3 = xin[xi + 3u];
      let x4 = xin[xi + 4u]; let x5 = xin[xi + 5u]; let x6 = xin[xi + 6u]; let x7 = xin[xi + 7u];
      let g = j >> 1u;`);
    for (let r = 0; r < R; r++) L.push(`    { let p = w8[wb${r} + j]; a${r} = a${r} + (q4dot(p.x, x0, x1) + q4dot(p.y, x2, x3) + q4dot(p.z, x4, x5) + q4dot(p.w, x6, x7)) * scales[sb${r} + g]; }`);
    L.push(`    j = j + ${WG}u;
    }`);
  
  } else {
  L.push(`  let ngr = n32 >> 1u;
  var j = t;
  loop {
    if (j >= ngr) { break; }
    let xi = j * 16u;
    let x0 = xin[xi]; let x1 = xin[xi + 1u]; let x2 = xin[xi + 2u]; let x3 = xin[xi + 3u];
    let x4 = xin[xi + 4u]; let x5 = xin[xi + 5u]; let x6 = xin[xi + 6u]; let x7 = xin[xi + 7u];
    let x8 = xin[xi + 8u]; let x9 = xin[xi + 9u]; let xa = xin[xi + 10u]; let xb = xin[xi + 11u];
    let xc = xin[xi + 12u]; let xd = xin[xi + 13u]; let xe = xin[xi + 14u]; let xf = xin[xi + 15u];`);
  for (let r = 0; r < R; r++) L.push(`    { let p = w8[wb${r} + 2u * j]; let q = w8[wb${r} + 2u * j + 1u];
      a${r} = a${r} + (q4dot(p.x, x0, x1) + q4dot(p.y, x2, x3) + q4dot(p.z, x4, x5) + q4dot(p.w, x6, x7)
                     + q4dot(q.x, x8, x9) + q4dot(q.y, xa, xb) + q4dot(q.z, xc, xd) + q4dot(q.w, xe, xf)) * scales[sb${r} + j]; }`);
  L.push(`    j = j + ${WG}u;
  }`);
  }
  for (let r = 0; r < R; r++) L.push(`  red[${r * WG}u + t] = a${r};`);
  L.push(`  workgroupBarrier();
  var stride = ${WG / 2}u;
  loop {
    if (stride == 0u) { break; }
    if (t < stride) {`);
  for (let r = 0; r < R; r++) L.push(`      red[${r * WG}u + t] = red[${r * WG}u + t] + red[${r * WG}u + t + stride];`);
  L.push(`    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (t < ${R}u && row0 + t < mp.rows) { yout[row0 + t] = red[t * ${WG}u]; }
}`);
  return L.join('\n');
}

// Q4 matvec candidates [rows per workgroup, threads, 32-weight blocks per step].
// M3 Chrome 11-18: current kernel 4.3 ms/layer (14B), r4w32 2.6 ms. Each device
// times them on its own weights and keeps the fastest (tuneMatvec).
const Q4_CANDIDATES = [[4, 32, 1], [2, 32, 1], [8, 32, 1], [4, 64, 1], [4, 32, 2], [8, 32, 2]];
function q4Pipelines(device, layout) {
  return Q4_CANDIDATES.map(([R, WG, V]) => ({ name: `r${R}w${WG}v${V}`, rows: R,
    pl: device.createComputePipeline({ layout, compute: {
      module: device.createShaderModule({ code: genQ4(R, WG, V) }), entryPoint: 'main' } }) }));
}

const ATTN_MAX_CTX = 2048;   // = the `scores` array in the attention kernel
export async function createEngine(shardUrl, opts = {}) {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await gpuAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  const adapterInfo = adapter.info || {};
  const features = Array.from(adapter.features || []).sort();
  // ask for this GPU's real buffer limits: a mixture-of-experts layer keeps all
  // its experts in one ~200 MB matrix (the default binding limit is 128 MB)
  const lim = adapter.limits || {};
  const device = await adapter.requestDevice({ requiredLimits: {
    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
    maxBufferSize: lim.maxBufferSize } });
  device.addEventListener('uncapturederror', (e) => {
    console.error('GPU error:', e.error.message);
  });
  const lostInfo = { why: null };
  device.lost.then((info) => {
    lostInfo.why = (info.reason || '') + ' ' + (info.message || '');
    console.error('GPU device lost:', info.reason, info.message);
    if (opts.onStatus) opts.onStatus('GPU device lost: ' + info.reason, 'bad');
  });

  // Weights go to the GPU tensor by tensor as the slice streams in (see readBody).
  const gpu = new Map();
  const uploadTensor = (t, view) => {           // view = this tensor's bytes
    const weightBytes = t.quant === 'int8' ? t.rows * t.cols
                      : t.quant === 'int4' ? t.rows * t.cols / 2 : t.nbytes;
    const old = gpu.get(t.key);
    if (old) { old.w.destroy(); if (old.s) old.s.destroy(); }   // a re-download
    const wbuf = device.createBuffer({ size: Math.max(16, Math.ceil(weightBytes / 16) * 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(wbuf, 0, view.subarray(0, weightBytes));
    let sbuf = null;
    if (t.quant === 'int8' || t.quant === 'int4') {
      const so = t.scale_offset - t.weight_offset;
      const sb = t.scale_bytes || t.rows * 4;
      sbuf = device.createBuffer({ size: Math.max(16, sb),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(sbuf, 0, view.subarray(so, so + sb));
    }
    gpu.set(t.key, { w: wbuf, s: sbuf, rows: t.rows, cols: t.cols, quant: t.quant });
  };
  // Prove each layer before the next one downloads (2026-11-21): its upload must
  // not hit out-of-memory, one of its matrices must run and give finite numbers,
  // and not be far slower than the first layer (a sign the GPU is swapping).
  // A layer that fails stops the load: the device reports how many it proved
  // (partial) instead of being killed a few layers deeper.
  const sayP = opts.onStatus || (() => {});
  const startLayer = (() => { const u = new URL(shardUrl, typeof location !== 'undefined' && location.href ? location.href : 'http://host/');
    return +u.searchParams.get('start'); })();
  const partial = (layer, why) => {
    const err = new Error(`partial:${layer - startLayer}:${why}`);
    err.partial = true; err.proven = layer - startLayer; err.why = why;
    try { for (const g of gpu.values()) { g.w.destroy(); if (g.s) g.s.destroy(); } device.destroy(); } catch (e) {}
    return err;
  };
  let checkPl = null, baseMs = null;
  const checkLayer = async (layer) => {
    const mats = [...gpu.entries()].filter(([k, g]) => k.startsWith(layer + '.') && (g.quant === 'int4' || g.quant === 'int8'))
      .sort((a, b) => b[1].rows * b[1].cols - a[1].rows * a[1].cols);
    if (!mats.length) return null;
    const [key, g] = mats[0];
    if (!checkPl) {
      const mod = device.createShaderModule({ code: SHADER_SRC });
      const ro = { type: 'read-only-storage' };
      const bgl = device.createBindGroupLayout({ entries: [0, 1, 2].map((b) => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: ro }))
        .concat([{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                 { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }]) });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      checkPl = { bgl, q4: device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'matvec_q4' } }),
                  i8: device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'matvec_i8' } }) };
    }
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const xin = device.createBuffer({ size: Math.max(16, g.cols * 4), usage: S });
    const y = device.createBuffer({ size: Math.max(16, g.rows * 4), usage: S | GPUBufferUsage.COPY_SRC });
    const rd = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const un = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const xv = new Float32Array(g.cols); for (let i = 0; i < g.cols; i++) xv[i] = Math.sin(i * 0.37) * 0.5;
    device.queue.writeBuffer(xin, 0, xv);
    device.queue.writeBuffer(un, 0, new Uint32Array([g.rows, g.cols, 0, 0]));
    const pl = g.quant === 'int4' ? checkPl.q4 : checkPl.i8;
    const bg = device.createBindGroup({ layout: checkPl.bgl, entries: [
      { binding: 0, resource: { buffer: g.w } }, { binding: 1, resource: { buffer: g.s } },
      { binding: 2, resource: { buffer: xin } }, { binding: 3, resource: { buffer: y } }, { binding: 4, resource: { buffer: un } }] });
    const times = [];
    let finite = true;
    for (let r = 0; r < 3; r++) {
      const t = performance.now(), e = device.createCommandEncoder(), p = e.beginComputePass();
      p.setPipeline(pl); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(g.rows / 4)); p.end();
      if (r === 2) e.copyBufferToBuffer(y, 0, rd, 0, Math.min(256, g.rows * 4));
      device.queue.submit([e.finish()]);
      if (r === 2) {
        await rd.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(rd.getMappedRange().slice(0));
        rd.unmap();
        finite = out.every((v) => Number.isFinite(v));
      } else await device.queue.onSubmittedWorkDone();
      times.push(performance.now() - t);
    }
    for (const b of [xin, y, rd, un]) b.destroy();
    return { key, ms: times.sort((a, b) => a - b)[1], finite };
  };
  const { manifest } = await loadLayers(shardUrl, { ...opts,
    regionsFor: (m) => m.tensors.map((t) => ({ start: t.weight_offset,
      end: t.weight_offset + t.nbytes, put: (v) => uploadTensor(t, v) })),
    onLayerStart: async (layer) => {
      device.pushErrorScope('out-of-memory');
      if (opts.onLayerStart) await opts.onLayerStart(layer);
    },
    onLayerDone: async (layer, m, n, total) => {
      await device.queue.onSubmittedWorkDone();
      const oom = await device.popErrorScope();
      if (oom) throw partial(layer, 'out of GPU memory');
      if (lostInfo.why) throw partial(layer, 'GPU lost: ' + lostInfo.why);
      let chk = null;
      try { chk = await checkLayer(layer); } catch (e) { throw partial(layer, 'check failed: ' + e.message); }
      if (chk && !chk.finite) throw partial(layer, 'wrong numbers from ' + chk.key);
      if (chk) {
        if (baseMs === null) baseMs = chk.ms;
        else if (chk.ms > Math.max(4 * baseMs, baseMs + 8)) {
          // 11-30 (live: the RTX stopped at 3 layers from one slow reading just after its page
          // reopened, and the crew then counted it as holding 3): a slow layer is measured twice
          // more; only a slowdown that repeats means the GPU is swapping
          const again = [];
          for (let k = 0; k < 2; k++) { try { const c = await checkLayer(layer); if (c) again.push(c.ms); } catch (e) {} }
          const best = again.length ? Math.min(...again) : chk.ms;
          if (best > Math.max(4 * baseMs, baseMs + 8)) throw partial(layer, `layer ran ${(best / baseMs).toFixed(1)}x slower than the first (3 times)`);
          sayP(`layer ${layer}: one slow reading (${chk.ms.toFixed(1)} ms), fine on re-check (${best.toFixed(1)} ms)`, 'muted');
        }
      }
      sayP(`layer ${layer} proven (${n} of ${total})`, 'ok');
      if (opts.onLayerDone) await opts.onLayerDone(layer, m, n, total);
    } });
  const say = opts.onStatus || (() => {});
  const module = device.createShaderModule({ code: SHADER_SRC });
  const info = await module.getCompilationInfo();
  const shaderErrors = info.messages.filter(m => m.type === 'error');
  if (shaderErrors.length) {
    throw new Error('shader: ' + shaderErrors.map(m => m.message).join('; ').slice(0, 400));
  }

  const pipe = {};
  for (const name of ['rmsnorm', 'rmsnorm_nr', 'qk_norm_rope', 'qk_norm_rope_nr', 'kv_write', 'kv_write_nr',
                      'attention', 'attention_nr',
                      'add_kernel', 'swiglu']) {
    pipe[name] = device.createComputePipeline({ layout: 'auto',
                                                compute: { module, entryPoint: name } });
  }
  // Both matvec variants share one explicit layout so a bind group works with
  // either ('auto' layouts are specific to one pipeline).
  const ro = { type: 'read-only-storage' };
  const mvBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: ro },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: ro },
    { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: ro },
    { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
  ] });
  const mvLayout = device.createPipelineLayout({ bindGroupLayouts: [mvBGL] });
  for (const name of ['matvec_i8', 'matvec_i8_r8', 'matvec_q4']) {
    pipe[name] = device.createComputePipeline({ layout: mvLayout,
                                                compute: { module, entryPoint: name } });
  }
  for (const name of ['moe_route', 'moe_q4', 'moe_compact', 'moe_q4g', 'moe_swiglu', 'moe_combine']) {
    pipe[name] = device.createComputePipeline({ layout: 'auto',
                                                compute: { module, entryPoint: name } });
  }
  // Batched kernels: one pipeline per row count (NR is a constant so the
  // per-row accumulators stay in registers), built on first use.
  const nrPipes = {};
  const nrPipe = (name, nr) => nrPipes[name + nr] || (nrPipes[name + nr] =
    device.createComputePipeline({ layout: mvLayout,
      compute: { module, entryPoint: name, constants: { NR: nr } } }));
  const MV_VARIANTS = { r4: { pl: pipe.matvec_i8, rows: 4 },
                        r8: { pl: pipe.matvec_i8_r8, rows: 8 } };
  const mvPick = {};   // matrix key -> variant name, set by tuneMatvec()
  const q4Pick = {};   // matrix key -> {pl, rows} Q4 variant, set by tuneMatvec()
  const warm = { on: false, passes: 0 };
  let q4Cands = null;
  // Q4: time every candidate kernel on this device's real weights (first layer
  // of the slice), keep the fastest that matches the reference kernel.
  async function tuneQ4(reps) {
    const L = manifest.start;
    if (!q4Cands) q4Cands = q4Pipelines(device, mvLayout);
    const ref = { name: 'base', rows: 4, pl: pipe.matvec_q4 };
    const mats = { q: [h, q, QD], k: [h, k, KVD], o: [attn, proj, H],
                   gate: [h, gate, INTER], down: [act, proj, H] };
    const outBuf = device.createBuffer({ size: Math.max(QD, KVD, H, INTER) * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    for (const [buf, n] of [[h, H], [attn, QD], [act, INTER]]) {
      const v = new Float32Array(n);
      for (let i = 0; i < n; i++) v[i] = Math.sin(i * 0.37) * 0.5;
      device.queue.writeBuffer(buf, 0, v);
    }
    const runOnce = async (v, key, src, dst, rows, times, readOut) => {
      const t = performance.now();
      const e = device.createCommandEncoder();
      const p = e.beginComputePass();
      p.setPipeline(v.pl);
      p.setBindGroup(0, matvec(L, key, src, dst));
      for (let i = 0; i < times; i++) p.dispatchWorkgroups(Math.ceil(rows / v.rows));
      p.end();
      if (readOut) e.copyBufferToBuffer(dst, 0, outBuf, 0, rows * 4);
      device.queue.submit([e.finish()]);
      if (readOut) {
        await outBuf.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(outBuf.getMappedRange().slice(0, rows * 4));
        outBuf.unmap();
        return out;
      }
      await device.queue.onSubmittedWorkDone();
      return performance.now() - t;
    };
    const result = {};
    for (const [key, [src, dst, rows]] of Object.entries(mats)) {
      if (!gpu.get(`${L}.${key}`)) continue;     // e.g. no dense gate/down in an MoE slice
      const want = await runOnce(ref, key, src, dst, rows, 1, true);
      let maxRef = 1e-6;
      for (let i = 0; i < rows; i++) maxRef = Math.max(maxRef, Math.abs(want[i]));
      await runOnce(ref, key, src, dst, rows, reps, false);
      let n = reps;
      let tBase = (await runOnce(ref, key, src, dst, rows, n, false)) / n;
      // small matrices: repeat until a measurement lasts ~20 ms, or noise picks
      n = Math.min(400, Math.max(reps, Math.ceil(20 / Math.max(tBase, 0.01))));
      tBase = (await runOnce(ref, key, src, dst, rows, n, false)) / n;
      let best = null, tBest = tBase, worstDiff = 0;
      for (const v of q4Cands) {
        const got = await runOnce(v, key, src, dst, rows, 1, true);
        let d = 0;
        for (let i = 0; i < rows; i++) d = Math.max(d, Math.abs(got[i] - want[i]));
        if (d / maxRef > 1e-3) continue;            // disagrees: never used
        worstDiff = Math.max(worstDiff, d / maxRef);
        await runOnce(v, key, src, dst, rows, reps, false);
        const tv = (await runOnce(v, key, src, dst, rows, n, false)) / n;
        if (tv < tBest * 0.97) { best = v; tBest = tv; }
      }
      if (best) q4Pick[key] = best; else delete q4Pick[key];
      result[key] = { pick: best ? best.name : 'base', base: +tBase.toFixed(2),
                      best: +tBest.toFixed(2), rel_diff: +worstDiff.toExponential(1), q4: true };
    }
    if (q4Pick.k) q4Pick.v = q4Pick.k; else delete q4Pick.v;
    if (q4Pick.gate) q4Pick.up = q4Pick.gate; else delete q4Pick.up;
    outBuf.destroy();
    return result;
  }

  const H = manifest.hidden, HD = manifest.head_dim;
  const QD = manifest.heads * HD, KVD = manifest.kv_heads * HD;
  const INTER = manifest.intermediate;
  const mvGroups = (rows) => Math.ceil(rows / 4);   // MV_ROWS in the shader
  const MAX_CTX = Math.min(opts.maxCtx || 1024, ATTN_MAX_CTX);   // never past the attention kernel's slots

  // COPY_DST so the host can seed a buffer (input vector), COPY_SRC so we can
  // read results back.
  const storage = (n) => device.createBuffer({
    size: Math.max(16, n * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });

  // Activation buffers hold up to MAXB rows (row r at r*dim) for batched passes.
  const MAXB = 8;
  // 12-02: grouped experts for batches (tests switch it off to compare: globalThis.NDC_MOE_GROUPED = false)
  const MOE_GROUPED = globalThis.NDC_MOE_GROUPED === true;   // off until it measures faster (it didn't at 8 words: 5.1 -> 8.9 ms a layer)
  const MOE_ONE_ROW = /intel/i.test(String(adapterInfo.vendor || '') + ' ' + String(adapterInfo.architecture || '')) &&
                      !/arc/i.test(String(adapterInfo.description || '') + ' ' + String(adapterInfo.architecture || ''));
  // 12-02 (the crew's prompt reading was slow and the log couldn't say which device or why): the
  // chip this page got, and whether it reads a prompt one word at a time
  const promptRead = { words: 0, ms: 0, passes: 0 };
  const x = storage(H * MAXB), h = storage(H * MAXB), tmp = storage(H * MAXB);
  const q = storage(QD * MAXB), k = storage(KVD * MAXB), v = storage(KVD * MAXB);
  const attn = storage(QD * MAXB), proj = storage(H * MAXB);
  const gate = storage(INTER * MAXB), up = storage(INTER * MAXB), act = storage(INTER * MAXB);
  const MOE = manifest.moe || null;
  const MI = MOE ? MOE.inter : 0, TOPK = MOE ? MOE.top_k : 0;
  const MOE_ROWS = 8;     // = MAXB below: a batch of prompt rows goes through each MoE kernel at once
  const moeGu = MOE ? storage(MOE_ROWS * TOPK * 2 * MI) : null, moeAct = MOE ? storage(MOE_ROWS * TOPK * MI) : null;
  const moeD = MOE ? storage(MOE_ROWS * TOPK * H) : null, moeSel = MOE ? storage(MOE_ROWS * 2 * TOPK) : null;
  const moeGrp = MOE ? storage(1 + 3 * MOE.experts + MOE_ROWS * TOPK) : null;   // 12-02: experts this batch picked, and who picked them
  reportDiag(`graphics chip for layers ${manifest.start}-${manifest.end}: ${[adapterInfo.vendor, adapterInfo.architecture, adapterInfo.description].filter(Boolean).join(' / ') || 'unknown'}` +
             (MOE ? `; prompt words ${MOE_ONE_ROW ? 'one at a time (Intel: avoids the Windows GPU reset)' : 'up to ' + MAXB + ' at a time'}` : ''));

  // One KV cache PER LAYER. A single shared cache is subtly wrong: each layer
  // overwrites the previous layer's keys, which only happens to be harmless
  // when the whole cache is one position long (batch of one, first token).
  // ...and one set of those per conversation, so several questions can be in
  // the chain at once (throughput mode). Made on first use, oldest dropped
  // past MAX_SESSIONS.
  const MAX_SESSIONS = opts.maxSessions || 4;
  const kvSets = new Map();
  const makeKv = () => {
    const m = new Map();
    for (let layer = manifest.start; layer < manifest.end; layer++) {
      m.set(layer, {
        k: device.createBuffer({ size: MAX_CTX * KVD * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }),
        v: device.createBuffer({ size: MAX_CTX * KVD * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }),
      });
    }
    return m;
  };
  const dropKv = (m) => { for (const c of m.values()) { c.k.destroy(); c.v.destroy(); } };
  device.pushErrorScope('out-of-memory');
  let kv = makeKv();
  await device.queue.onSubmittedWorkDone();
  if (await device.popErrorScope()) throw partial(manifest.end - 1, 'no room for the conversation memory (KV cache)');
  kvSets.set('chat', kv);
  function useSession(id) {
    id = id || 'chat';
    let m = kvSets.get(id);
    if (m) { kvSets.delete(id); kvSets.set(id, m); }      // most recent last
    else {
      while (kvSets.size >= MAX_SESSIONS) {
        // oldest first, but never Scout's own conversation on this device ('local')
        const victim = [...kvSets.entries()].find(([k]) => k !== 'local') || kvSets.entries().next().value;
        const [oldId, oldKv] = victim;
        kvSets.delete(oldId); if (oldKv !== kv) dropKv(oldKv);
        noteEvict(oldId, id, kvSets);
      }
      m = makeKv(); kvSets.set(id, m);
    }
    kv = m;
  }
  function endSession(id) {
    id = id || 'chat';
    const m = kvSets.get(id);
    if (m && kvSets.size > 1) { kvSets.delete(id); dropKv(m); if (kv === m) kv = kvSets.values().next().value; }
  }
  // spare lane for a second guess: dst := first `keep` positions of src (GPU copy,
  // queued in order before any later forward)
  function fork(src, dst, keep) {
    const s0 = kvSets.get(src || 'chat');
    if (!s0 || !keep) return;
    const cur = kv; useSession(dst); const d0 = kv; kv = cur;
    const bytes = Math.min(keep, MAX_CTX) * KVD * 4;
    const enc = device.createCommandEncoder();
    for (const [layer, c] of s0) {
      const d = d0.get(layer);
      enc.copyBufferToBuffer(c.k, 0, d.k, 0, bytes);
      enc.copyBufferToBuffer(c.v, 0, d.v, 0, bytes);
    }
    device.queue.submit([enc.finish()]);
  }

  const unif = (n = 16) => device.createBuffer({ size: Math.max(16, n),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const u = {};
  for (let l = manifest.start; l < manifest.end; l++) {
    u[l] = {};
    for (const key of ['q', 'k', 'v', 'o', 'gate', 'up', 'down']) u[l][key] = unif();
    u[l].inNorm = unif(); u[l].postNorm = unif();
    u[l].qRope = unif(); u[l].kRope = unif();
    u[l].kvk = unif(); u[l].kvv = unif();
    u[l].attn = unif(32);
    if (MOE) for (const key of ['moeR', 'moeGU', 'moeDn', 'moeSw', 'moeC', 'moeCp']) u[l][key] = unif(48);
  }

  // one token row of a mixture-of-experts feed-forward; *Off are byte offsets
  // (a row of a batch); the router/top-k/experts/combine never leave the GPU
  // n rows at once (n <= MOE_ROWS): rows are H floats apart in h / resBuf / outBuf
  function moeMlp(pass, layer, n, resBuf, outBuf) {
    const W = (k) => gpu.get(`${layer}.${k}`);
    const P = (ub, rowsPerE, cols, xstride, xbatch, ybatch) => {
      device.queue.writeBuffer(ub, 0, new Uint32Array([MOE.experts, TOPK, MI, H,
        rowsPerE, cols, xstride, MOE.norm_topk ? 1 : 0, xbatch, ybatch, n, 0]));
      return ub;
    };
    // 12-02: a batch of words reads each expert once (moe_q4g); one word keeps moe_q4
    const grouped = n > 1 && MOE_GROUPED;
    // entries by position; a null leaves that binding out (12-02: moe_q4g has no binding 5)
    const B = (pl, list) => device.createBindGroup({ layout: pl.getBindGroupLayout(0),
      entries: list.map((r, i) => r && { binding: i, resource: r }).filter(Boolean) });
    const U = u[layer];
    pass.setPipeline(pipe.moe_route);
    pass.setBindGroup(0, B(pipe.moe_route, [{ buffer: W('router').w }, { buffer: h }, { buffer: moeSel },
                                             { buffer: P(U.moeR, 0, H, 0, 0, 0) }]));
    pass.dispatchWorkgroups(1, n);
    const egu = W('egu'), edn = W('edown');
    const q4 = grouped ? pipe.moe_q4g : pipe.moe_q4;
    const used = Math.min(MOE.experts, n * TOPK);            // at most this many experts picked
    if (grouped) {
      pass.setPipeline(pipe.moe_compact);
      pass.setBindGroup(0, B(pipe.moe_compact, [{ buffer: moeSel }, { buffer: moeGrp }, { buffer: P(U.moeCp, 0, 0, 0, 0, 0) }]));
      pass.dispatchWorkgroups(1);
    }
    pass.setPipeline(q4);
    pass.setBindGroup(0, B(q4, [{ buffer: egu.w }, { buffer: egu.s }, { buffer: h },
      { buffer: moeGu }, { buffer: P(U.moeGU, 2 * MI, H, 0, H, TOPK * 2 * MI) }, ...(grouped ? [null, { buffer: moeGrp }] : [{ buffer: moeSel }])]));
    if (grouped) pass.dispatchWorkgroups(Math.ceil(2 * MI / 4), used, 1);
    else pass.dispatchWorkgroups(Math.ceil(2 * MI / 4), TOPK, n);
    pass.setPipeline(pipe.moe_swiglu);
    pass.setBindGroup(0, B(pipe.moe_swiglu, [{ buffer: moeGu }, { buffer: moeAct },
                                              { buffer: P(U.moeSw, 0, 0, 0, 0, 0) }]));
    pass.dispatchWorkgroups(Math.ceil(TOPK * MI / 128), n);
    pass.setPipeline(q4);
    pass.setBindGroup(0, B(q4, [{ buffer: edn.w }, { buffer: edn.s }, { buffer: moeAct },
      { buffer: moeD }, { buffer: P(U.moeDn, H, MI, MI, TOPK * MI, TOPK * H) }, ...(grouped ? [null, { buffer: moeGrp }] : [{ buffer: moeSel }])]));
    if (grouped) pass.dispatchWorkgroups(Math.ceil(H / 4), used, 1);
    else pass.dispatchWorkgroups(Math.ceil(H / 4), TOPK, n);
    pass.setPipeline(pipe.moe_combine);
    pass.setBindGroup(0, B(pipe.moe_combine, [{ buffer: resBuf }, { buffer: moeD }, { buffer: moeSel },
      { buffer: outBuf }, { buffer: P(U.moeC, 0, 0, 0, 0, 0) }]));
    pass.dispatchWorkgroups(Math.ceil(H / 128), n);
  }

  function matvec(layer, key, src, dst, nr = 0) {
    const t = gpu.get(`${layer}.${key}`);
    device.queue.writeBuffer(u[layer][key], 0,
      new Uint32Array([t.rows, t.cols, nr, 0]));
    const bg = device.createBindGroup({ layout: mvBGL,
      entries: [{binding:0,resource:{buffer:t.w}}, {binding:1,resource:{buffer:t.s}},
                {binding:2,resource:{buffer:src}}, {binding:3,resource:{buffer:dst}},
                {binding:4,resource:{buffer:u[layer][key]}}] });
    return bg;
  }

  // struct NormParams { n: u32, eps: f32, ... } — write u32 then f32
  function writeNorm(buf, n, eps) {
    const ab = new ArrayBuffer(16);
    new DataView(ab).setUint32(0, n, true);
    new DataView(ab).setFloat32(4, eps, true);
    device.queue.writeBuffer(buf, 0, ab);
  }

  function bindRms(layer, norm, src, dst) {
    const t = gpu.get(`${layer}.${norm}`);
    writeNorm(u[layer][norm === 'in_norm' ? 'inNorm' : 'postNorm'], H, manifest.eps);
    return device.createBindGroup({ layout: pipe.rmsnorm.getBindGroupLayout(0),
      entries: [{binding:0,resource:{buffer:src}}, {binding:1,resource:{buffer:t.w}},
                {binding:2,resource:{buffer:dst}},
                {binding:3,resource:{buffer:u[layer][norm === 'in_norm' ? 'inNorm' : 'postNorm']}}] });
  }

  // struct RopeParams { heads: u32, head_dim: u32, position: u32, theta: f32 }
  function bindRope(layer, key, buf, heads, pl = pipe.qk_norm_rope) {
    const slot = (key === 'q' ? 'qRope' : 'kRope');
    const ub = u[layer][slot];
    const ab = new ArrayBuffer(16);
    const dv = new DataView(ab);
    dv.setUint32(0, heads, true);
    dv.setUint32(4, HD, true);
    dv.setUint32(8, position, true);
    dv.setFloat32(12, manifest.rope_theta, true);
    device.queue.writeBuffer(ub, 0, ab);
    return device.createBindGroup({ layout: pl.getBindGroupLayout(0),
      entries: [{binding:0,resource:{buffer:buf}},
                {binding:1,resource:{buffer:gpu.get(`${layer}.${key}_norm`).w}},
                {binding:2,resource:{buffer:ub}}] });
  }

  let position = 0;

  function mvDispatch(pass, layer, key, src, dst, rows, nr = 0) {
    if (nr > 1) {
      pass.setPipeline(nrPipe(gpu.get(`${layer}.${key}`).quant === 'int4' ? 'matvec_q4_nr' : 'matvec_i8_nr', nr));
      pass.setBindGroup(0, matvec(layer, key, src, dst, nr));
      pass.dispatchWorkgroups(Math.ceil(rows / 4));
      return;
    }
    if (gpu.get(`${layer}.${key}`).quant === 'int4') {
      const qv = q4Pick[key];
      pass.setPipeline(qv ? qv.pl : pipe.matvec_q4);
      pass.setBindGroup(0, matvec(layer, key, src, dst));
      pass.dispatchWorkgroups(Math.ceil(rows / (qv ? qv.rows : 4)));
      return;
    }
    const v = MV_VARIANTS[mvPick[key] || 'r4'];
    pass.setPipeline(v.pl);
    pass.setBindGroup(0, matvec(layer, key, src, dst));
    pass.dispatchWorkgroups(Math.ceil(rows / v.rows));
  }

  function runLayer(layer, enc) {
    const pass = enc.beginComputePass();
    // h = rmsnorm(x); q,k,v = W h
    pass.setPipeline(pipe.rmsnorm);
    pass.setBindGroup(0, bindRms(layer, 'in_norm', x, h));
    pass.dispatchWorkgroups(1);
    mvDispatch(pass, layer, 'q', h, q, QD);
    mvDispatch(pass, layer, 'k', h, k, KVD);
    mvDispatch(pass, layer, 'v', h, v, KVD);
    pass.setPipeline(pipe.qk_norm_rope);
    pass.setBindGroup(0, bindRope(layer, 'q', q, manifest.heads));
    pass.dispatchWorkgroups(manifest.heads);
    pass.setBindGroup(0, bindRope(layer, 'k', k, manifest.kv_heads));
    pass.dispatchWorkgroups(manifest.kv_heads);
    pass.setPipeline(pipe.kv_write);
    pass.setBindGroup(0, kvWrite(layer, 'kvk', k, kv.get(layer).k));
    pass.dispatchWorkgroups(1);
    pass.setBindGroup(0, kvWrite(layer, 'kvv', v, kv.get(layer).v));
    pass.dispatchWorkgroups(1);
    pass.setPipeline(pipe.attention);
    pass.setBindGroup(0, attnBind(layer));
    pass.dispatchWorkgroups(manifest.heads);              // one workgroup per query head
    mvDispatch(pass, layer, 'o', attn, proj, H);
    pass.setPipeline(pipe.add_kernel);
    pass.setBindGroup(0, addBind(x, proj, tmp)); pass.dispatchWorkgroups(Math.ceil(H / 128));
    pass.setPipeline(pipe.rmsnorm);
    pass.setBindGroup(0, bindRms(layer, 'post_norm', tmp, h));
    pass.dispatchWorkgroups(1);
    if (MOE) { moeMlp(pass, layer, 1, tmp, x); pass.end(); return; }
    mvDispatch(pass, layer, 'gate', h, gate, INTER);
    mvDispatch(pass, layer, 'up', h, up, INTER);
    pass.setPipeline(pipe.swiglu);
    pass.setBindGroup(0, swigluBind(gate, up, act)); pass.dispatchWorkgroups(Math.ceil(INTER / 128));
    mvDispatch(pass, layer, 'down', act, proj, H);
    pass.setPipeline(pipe.add_kernel);
    pass.setBindGroup(0, addBind(tmp, proj, x)); pass.dispatchWorkgroups(Math.ceil(H / 128));
    pass.end();
  }

  // n rows (2..8) in one pass: matvecs read each weight once for all rows.
  // Row r sits at position + r; all rows are written to the KV cache before
  // attention, and row r only reads slots up to its own position.
  function runLayerBatch(layer, enc, n) {
    const pass = enc.beginComputePass();
    const bindNorm = (norm, src, dst) => {
      const slot = norm === 'in_norm' ? 'inNorm' : 'postNorm';
      writeNorm(u[layer][slot], H, manifest.eps);
      return device.createBindGroup({ layout: pipe.rmsnorm_nr.getBindGroupLayout(0),
        entries: [{binding:0,resource:{buffer:src}},
                  {binding:1,resource:{buffer:gpu.get(`${layer}.${norm}`).w}},
                  {binding:2,resource:{buffer:dst}}, {binding:3,resource:{buffer:u[layer][slot]}}] });
    };
    pass.setPipeline(pipe.rmsnorm_nr);
    pass.setBindGroup(0, bindNorm('in_norm', x, h));
    pass.dispatchWorkgroups(n);
    mvDispatch(pass, layer, 'q', h, q, QD, n);
    mvDispatch(pass, layer, 'k', h, k, KVD, n);
    mvDispatch(pass, layer, 'v', h, v, KVD, n);
    pass.setPipeline(pipe.qk_norm_rope_nr);
    pass.setBindGroup(0, bindRope(layer, 'q', q, manifest.heads, pipe.qk_norm_rope_nr));
    pass.dispatchWorkgroups(manifest.heads, n);
    pass.setBindGroup(0, bindRope(layer, 'k', k, manifest.kv_heads, pipe.qk_norm_rope_nr));
    pass.dispatchWorkgroups(manifest.kv_heads, n);
    pass.setPipeline(pipe.kv_write_nr);
    pass.setBindGroup(0, kvWrite(layer, 'kvk', k, kv.get(layer).k, pipe.kv_write_nr));
    pass.dispatchWorkgroups(n);
    pass.setBindGroup(0, kvWrite(layer, 'kvv', v, kv.get(layer).v, pipe.kv_write_nr));
    pass.dispatchWorkgroups(n);
    pass.setPipeline(pipe.attention_nr);
    pass.setBindGroup(0, attnBind(layer, pipe.attention_nr));
    pass.dispatchWorkgroups(manifest.heads, n);           // one workgroup per query head
    mvDispatch(pass, layer, 'o', attn, proj, H, n);
    pass.setPipeline(pipe.add_kernel);
    pass.setBindGroup(0, addBind(x, proj, tmp)); pass.dispatchWorkgroups(Math.ceil(n * H / 128));
    pass.setPipeline(pipe.rmsnorm_nr);
    pass.setBindGroup(0, bindNorm('post_norm', tmp, h));
    pass.dispatchWorkgroups(n);
    if (MOE) { moeMlp(pass, layer, n, tmp, x); pass.end(); return; }   // all n rows in each MoE kernel
    mvDispatch(pass, layer, 'gate', h, gate, INTER, n);
    mvDispatch(pass, layer, 'up', h, up, INTER, n);
    pass.setPipeline(pipe.swiglu);
    pass.setBindGroup(0, swigluBind(gate, up, act)); pass.dispatchWorkgroups(Math.ceil(n * INTER / 128));
    mvDispatch(pass, layer, 'down', act, proj, H, n);
    pass.setPipeline(pipe.add_kernel);
    pass.setBindGroup(0, addBind(tmp, proj, x)); pass.dispatchWorkgroups(Math.ceil(n * H / 128));
    pass.end();
  }

  // 11-25 batched decode (Deep Brief waves): row r is the next token of a DIFFERENT
  // conversation, at its own position, with its own KV cache. Matvecs and the MoE
  // read each weight once for all rows (as in runLayerBatch); rope, the KV write and
  // attention run per row on that row's slice of the buffers (bound at a byte
  // offset) with that row's own uniforms (position is the same for every layer, so
  // one uniform set per row serves the whole pass).
  const rowU = [];
  for (let r = 0; r < MAXB; r++) rowU.push({ qRope: unif(), kRope: unif(), kv: unif(), attn: unif(32) });
  const ALIGN = device.limits ? device.limits.minStorageBufferOffsetAlignment || 256 : 256;
  const multiAligned = (H * 4) % ALIGN === 0 && (QD * 4) % ALIGN === 0 && (KVD * 4) % ALIGN === 0;
  function writeRowUniforms(r, pos) {
    const rope = (heads) => { const ab = new ArrayBuffer(16), dv = new DataView(ab);
      dv.setUint32(0, heads, true); dv.setUint32(4, HD, true); dv.setUint32(8, pos, true);
      dv.setFloat32(12, manifest.rope_theta, true); return ab; };
    device.queue.writeBuffer(rowU[r].qRope, 0, rope(manifest.heads));
    device.queue.writeBuffer(rowU[r].kRope, 0, rope(manifest.kv_heads));
    device.queue.writeBuffer(rowU[r].kv, 0, new Uint32Array([KVD, pos, MAX_CTX, 0]));
    device.queue.writeBuffer(rowU[r].attn, 0, new Uint32Array([manifest.kv_heads,
      manifest.heads / manifest.kv_heads, HD, pos, MAX_CTX, 0, 0, 0]));
  }
  function runLayerMulti(layer, enc, rowsKv) {
    const n = rowsKv.length;
    const pass = enc.beginComputePass();
    const bindNorm = (norm, src, dst) => {
      const slot = norm === 'in_norm' ? 'inNorm' : 'postNorm';
      writeNorm(u[layer][slot], H, manifest.eps);
      return device.createBindGroup({ layout: pipe.rmsnorm_nr.getBindGroupLayout(0),
        entries: [{binding:0,resource:{buffer:src}},
                  {binding:1,resource:{buffer:gpu.get(`${layer}.${norm}`).w}},
                  {binding:2,resource:{buffer:dst}}, {binding:3,resource:{buffer:u[layer][slot]}}] });
    };
    const at = (buf, r, per) => ({ buffer: buf, offset: r * per * 4, size: per * 4 });
    pass.setPipeline(pipe.rmsnorm_nr);
    pass.setBindGroup(0, bindNorm('in_norm', x, h));
    pass.dispatchWorkgroups(n);
    mvDispatch(pass, layer, 'q', h, q, QD, n);
    mvDispatch(pass, layer, 'k', h, k, KVD, n);
    mvDispatch(pass, layer, 'v', h, v, KVD, n);
    for (let r = 0; r < n; r++) {
      const cache = rowsKv[r].get(layer);
      pass.setPipeline(pipe.qk_norm_rope);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.qk_norm_rope.getBindGroupLayout(0),
        entries: [{binding:0,resource:at(q, r, QD)}, {binding:1,resource:{buffer:gpu.get(`${layer}.q_norm`).w}},
                  {binding:2,resource:{buffer:rowU[r].qRope}}] }));
      pass.dispatchWorkgroups(manifest.heads);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.qk_norm_rope.getBindGroupLayout(0),
        entries: [{binding:0,resource:at(k, r, KVD)}, {binding:1,resource:{buffer:gpu.get(`${layer}.k_norm`).w}},
                  {binding:2,resource:{buffer:rowU[r].kRope}}] }));
      pass.dispatchWorkgroups(manifest.kv_heads);
      pass.setPipeline(pipe.kv_write);
      for (const [src, dst] of [[k, cache.k], [v, cache.v]]) {
        pass.setBindGroup(0, device.createBindGroup({ layout: pipe.kv_write.getBindGroupLayout(0),
          entries: [{binding:0,resource:at(src, r, KVD)}, {binding:1,resource:{buffer:dst}},
                    {binding:2,resource:{buffer:rowU[r].kv}}] }));
        pass.dispatchWorkgroups(1);
      }
      pass.setPipeline(pipe.attention);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.attention.getBindGroupLayout(0),
        entries: [{binding:0,resource:at(q, r, QD)}, {binding:1,resource:{buffer:cache.k}},
                  {binding:2,resource:{buffer:cache.v}}, {binding:3,resource:at(attn, r, QD)},
                  {binding:4,resource:{buffer:rowU[r].attn}}] }));
      pass.dispatchWorkgroups(manifest.heads);
    }
    mvDispatch(pass, layer, 'o', attn, proj, H, n);
    pass.setPipeline(pipe.add_kernel);
    pass.setBindGroup(0, addBind(x, proj, tmp)); pass.dispatchWorkgroups(Math.ceil(n * H / 128));
    pass.setPipeline(pipe.rmsnorm_nr);
    pass.setBindGroup(0, bindNorm('post_norm', tmp, h));
    pass.dispatchWorkgroups(n);
    if (MOE) { moeMlp(pass, layer, n, tmp, x); pass.end(); return; }
    mvDispatch(pass, layer, 'gate', h, gate, INTER, n);
    mvDispatch(pass, layer, 'up', h, up, INTER, n);
    pass.setPipeline(pipe.swiglu);
    pass.setBindGroup(0, swigluBind(gate, up, act)); pass.dispatchWorkgroups(Math.ceil(n * INTER / 128));
    mvDispatch(pass, layer, 'down', act, proj, H, n);
    pass.setPipeline(pipe.add_kernel);
    pass.setBindGroup(0, addBind(tmp, proj, x)); pass.dispatchWorkgroups(Math.ceil(n * H / 128));
    pass.end();
  }

  function kvWrite(layer, slot, src, cache, pl = pipe.kv_write) {
    device.queue.writeBuffer(u[layer][slot], 0,
      new Uint32Array([KVD, position, MAX_CTX, 0]));
    return device.createBindGroup({ layout: pl.getBindGroupLayout(0),
      entries: [{binding:0,resource:{buffer:src}}, {binding:1,resource:{buffer:cache}},
                {binding:2,resource:{buffer:u[layer][slot]}}] });
  }

  function attnBind(layer, pl = pipe.attention) {
    device.queue.writeBuffer(u[layer].attn, 0, new Uint32Array([manifest.kv_heads,
      manifest.heads / manifest.kv_heads, HD, position, MAX_CTX, 0, 0, 0]));
    return device.createBindGroup({ layout: pl.getBindGroupLayout(0),
      entries: [{binding:0,resource:{buffer:q}},
                {binding:1,resource:{buffer:kv.get(layer).k}},
                {binding:2,resource:{buffer:kv.get(layer).v}},
                {binding:3,resource:{buffer:attn}},
                {binding:4,resource:{buffer:u[layer].attn}}] });
  }

  function addBind(a, b, y) {
    return device.createBindGroup({ layout: pipe.add_kernel.getBindGroupLayout(0),
      entries: [{binding:0,resource:{buffer:a}}, {binding:1,resource:{buffer:b}},
                {binding:2,resource:{buffer:y}}] });
  }

  function swigluBind(a, b, y) {
    return device.createBindGroup({ layout: pipe.swiglu.getBindGroupLayout(0),
      entries: [{binding:0,resource:{buffer:a}}, {binding:1,resource:{buffer:b}},
                {binding:2,resource:{buffer:y}}] });
  }

  const readback = device.createBuffer({ size: H * 4 * MAXB,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  const timing = { n: 0, encode: 0, wait: 0 };
  // Scout on a device: the edges (token embeddings, also the output layer since
  // small Qwen3 models tie them, + final norm), uploaded like any slice.
  let turn = Promise.resolve();
  const joinQ = []; let joinBusy = false;    // steps waiting to run together (stepJoined)
  let headT = null;
  if (opts.headUrl) {
    const hm = await (await fetch(opts.headUrl + (opts.headUrl.includes('?') ? '&' : '?') + 'meta=1',
                                  opts.signal ? { signal: opts.signal } : undefined)).json();
    device.pushErrorScope('out-of-memory');
    await loadSlice(opts.headUrl, { ...opts, manifest: { ...hm, start: 'head', end: 'head' }, onProgress: opts.onHeadProgress || null,
      regionsFor: (m) => m.tensors.map((t) => ({ start: t.weight_offset, end: t.weight_offset + t.nbytes, put: (v) => uploadTensor(t, v) })) });
    await device.queue.onSubmittedWorkDone();
    if (await device.popErrorScope()) throw partial(manifest.end, 'no room for the input/output layers');
    const E = gpu.get('embed'), FN = gpu.get('final_norm'), V = hm.vocab;
    const st = (n) => device.createBuffer({ size: Math.max(16, n * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const uni = () => device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const embedPl = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'embed_q4' } });
    const argPl = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'argmax_k' } });
    const eu = uni(), normU = uni(), lmU = uni(), argU = uni();
    const hn = st(H), logits = st(V), idxBuf = st(4);
    const idxRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    writeNorm(normU, H, hm.eps || manifest.eps);
    device.queue.writeBuffer(lmU, 0, new Uint32Array([V, H, 0, 0]));
    device.queue.writeBuffer(argU, 0, new Uint32Array([V, 0, 0, 0]));
    headT = { V, eu, hn, logits, idxBuf, idxRead, embedPl, argPl,
      embedBG: device.createBindGroup({ layout: embedPl.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: E.w } }, { binding: 1, resource: { buffer: E.s } },
        { binding: 2, resource: { buffer: x } }, { binding: 3, resource: { buffer: eu } }] }),
      normBG: device.createBindGroup({ layout: pipe.rmsnorm.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: x } }, { binding: 1, resource: { buffer: FN.w } },
        { binding: 2, resource: { buffer: hn } }, { binding: 3, resource: { buffer: normU } }] }),
      lmBG: device.createBindGroup({ layout: mvBGL, entries: [
        { binding: 0, resource: { buffer: E.w } }, { binding: 1, resource: { buffer: E.s } },
        { binding: 2, resource: { buffer: hn } }, { binding: 3, resource: { buffer: logits } },
        { binding: 4, resource: { buffer: lmU } }] }),
      argBG: device.createBindGroup({ layout: argPl.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: logits } }, { binding: 1, resource: { buffer: idxBuf } },
        { binding: 2, resource: { buffer: argU } }] }) };
  }
  return {
    manifest,
    dispose() { warm.on = false; try { device.destroy(); } catch (e) {} },
    get position() { return position; },
    get lostWhy() { return lostInfo.why; },
    isMoe: !!MOE,
    useSession,
    fork,
    // Keep the GPU clocked up between this device's turns: while `active()` and
    // not `busy()`, run one throwaway matvec (first layer's q) back to back.
    // Waiting phones showed ~30 ms of fixed GPU time per pass (11-18), likely
    // clocks dropping while the rest of the chain works. Devices are plugged in.
    startWarm(busy, active) {
      if (warm.on) return;
      warm.on = true;
      const L = manifest.start, t = gpu.get(`${L}.q`);
      const dst = device.createBuffer({ size: t.rows * 4, usage: GPUBufferUsage.STORAGE });
      const un = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(un, 0, new Uint32Array([t.rows, t.cols, 0, 0]));
      const bg = device.createBindGroup({ layout: mvBGL, entries: [
        {binding:0,resource:{buffer:t.w}}, {binding:1,resource:{buffer:t.s}},
        {binding:2,resource:{buffer:h}}, {binding:3,resource:{buffer:dst}},
        {binding:4,resource:{buffer:un}}] });
      const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
      (async () => {
        try {
          while (warm.on) {
            if (busy() || !active()) { await sleep(busy() ? 1 : 50); continue; }
            const v = t.quant === 'int4' ? (q4Pick.q || { pl: pipe.matvec_q4, rows: 4 })
                                         : MV_VARIANTS[mvPick.q || 'r4'];
            const e = device.createCommandEncoder();
            const p = e.beginComputePass();
            p.setPipeline(v.pl); p.setBindGroup(0, bg);
            p.dispatchWorkgroups(Math.ceil(t.rows / v.rows));
            p.end();
            device.queue.submit([e.finish()]);
            await device.queue.onSubmittedWorkDone();
            warm.passes += 1;
          }
        } catch (e) { warm.on = false; }
      })();
    },
    stopWarm() { warm.on = false; },
    get warmPasses() { return warm.passes; },
    // Scout on a device: one token in (looked up on the GPU), all layers, then
    // final norm + output layer + argmax; returns the next token id (wantNext).
    // one caller at a time (Scout on this device + Scout's pool share an engine)
    exclusive(fn) { const r = turn.then(fn, fn); turn = r.catch(() => {}); return r; },
    // 11-30 (Butch: real batching back, #179): one-word steps of different conversations that
    // are waiting here at the same time run as ONE pass (forwardMulti): the slow part of a pass
    // is reading the layer weights, so 4 conversations cost about what 1 does. A step that finds
    // nothing else waiting runs at once, as before (no added wait for a lone answer).
    joinedSteps: { joined: 0, passes: 0 },
    stepJoined(session, startPos, input) {
      const E = this;
      return new Promise((ok, bad) => {
        joinQ.push({ session, start_pos: startPos, input, ok, bad });
        if (joinBusy) return;
        joinBusy = true;
        (async () => {
          await null;                                   // steps sent at the same moment all join
          try {
            while (joinQ.length) {
              const take = [], seen = new Set();          // one row per conversation per pass
              for (let i = 0; i < joinQ.length && take.length < MAX_SESSIONS;) {
                if (seen.has(joinQ[i].session)) { i++; continue; }
                seen.add(joinQ[i].session); take.push(joinQ.splice(i, 1)[0]);
              }
              try {
                const out = await E.exclusive(async () => {
                  if (take.length === 1) { useSession(take[0].session); return await E.forward(take[0].input, take[0].start_pos); }
                  const X = new Float32Array(take.length * H);
                  take.forEach((t, i) => X.set(t.input, i * H));
                  return await E.forwardMulti(X, take.map((t) => ({ session: t.session, start_pos: t.start_pos })));
                });
                E.joinedSteps.passes += 1; E.joinedSteps.joined += take.length;
                take.forEach((t, i) => t.ok(out.slice(i * H, (i + 1) * H)));
              } catch (e) { take.forEach((t) => t.bad(e)); }
            }
          } finally { joinBusy = false; }
        })();
      });
    },
    get maxSessions() { return MAX_SESSIONS; },
    async step(tokenId, startPos, wantNext) {
      if (!headT) throw new Error('this engine has no input/output layers loaded');
      useSession('local');
      if (startPos >= MAX_CTX) throw new Error('context longer than ' + MAX_CTX);
      position = startPos;
      device.queue.writeBuffer(headT.eu, 0, new Uint32Array([tokenId, H, 0, 0]));
      const enc = device.createCommandEncoder();
      let p = enc.beginComputePass();
      p.setPipeline(headT.embedPl); p.setBindGroup(0, headT.embedBG); p.dispatchWorkgroups(Math.ceil(H / 8 / 64));
      p.end();
      for (let l = manifest.start; l < manifest.end; l++) runLayer(l, enc);
      if (wantNext) {
        p = enc.beginComputePass();
        p.setPipeline(pipe.rmsnorm); p.setBindGroup(0, headT.normBG); p.dispatchWorkgroups(1);
        p.setPipeline(pipe.matvec_q4); p.setBindGroup(0, headT.lmBG); p.dispatchWorkgroups(Math.ceil(headT.V / 4));
        p.setPipeline(headT.argPl); p.setBindGroup(0, headT.argBG); p.dispatchWorkgroups(1);
        p.end();
        enc.copyBufferToBuffer(headT.idxBuf, 0, headT.idxRead, 0, 4);
      }
      device.queue.submit([enc.finish()]);
      position = startPos + 1;
      if (!wantNext) return -1;
      await headT.idxRead.mapAsync(GPUMapMode.READ);
      try { return new Uint32Array(headT.idxRead.getMappedRange(0, 4).slice(0))[0]; }
      finally { headT.idxRead.unmap(); }
    },
    // parity checks: the logits of the last step that asked for the next token
    async lastLogits() {
      const rb = device.createBuffer({ size: headT.V * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = device.createCommandEncoder(); e.copyBufferToBuffer(headT.logits, 0, rb, 0, headT.V * 4);
      device.queue.submit([e.finish()]); await rb.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy(); return out;
    },
    get hasHead() { return !!headT; },
    reset(session) { position = 0; if (session && session !== 'chat') endSession(session); },
    truncate(keep) { position = keep; },
    stats() { return { position, layers: manifest.layers, start: manifest.start,
                       end: manifest.end, hidden: H, sessions: kvSets.size }; },
    // n rows (input = n*H floats) from startPos; chunks of up to 8 rows, each
    // chunk one command encoder, one submit, one read-back.
    // 12-02 (live: an RTX PC read prompts slower per layer than a Mac): one real word's pass vs the same
    // number of empty jobs launched the same way. Close = the time is the cost of each job (fewer,
    // bigger jobs help); far apart = the work itself (faster kernels help). Run once, idle, ~ms.
    async profilePass() {
      const PE = GPUComputePassEncoder.prototype, CE = GPUCommandEncoder.prototype;
      const d0 = PE.dispatchWorkgroups, b0 = CE.beginComputePass;
      let passes = 0, jobs = 0;
      const X = new Float32Array(H); for (let i = 0; i < H; i++) X[i] = Math.sin(i) * 0.01;
      useSession('chat');
      await this.forward(X, 0);                                   // warm
      PE.dispatchWorkgroups = function (...a) { jobs++; return d0.apply(this, a); };
      CE.beginComputePass = function (...a) { passes++; return b0.apply(this, a); };
      let t = performance.now();
      try { await this.forward(X, 1); } finally { PE.dispatchWorkgroups = d0; CE.beginComputePass = b0; }
      const realMs = performance.now() - t;
      position = 0;
      const mod = device.createShaderModule({ code: '@group(0) @binding(0) var<storage, read_write> z: array<f32>;\n@compute @workgroup_size(64) fn noop(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x == 4000000000u) { z[0] = 1.0; } }' });
      const pl = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'noop' } });
      const zb = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const rb = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const bg = device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: zb } }] });
      const per = Math.max(1, Math.round(jobs / Math.max(1, passes)));
      const empty = async () => {
        const enc = device.createCommandEncoder();
        for (let p = 0; p < passes; p++) { const pass = enc.beginComputePass(); pass.setPipeline(pl); pass.setBindGroup(0, bg); for (let k = 0; k < per; k++) pass.dispatchWorkgroups(1); pass.end(); }
        enc.copyBufferToBuffer(zb, 0, rb, 0, 256);
        device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ); rb.unmap();
      };
      await empty();
      t = performance.now(); await empty(); const emptyMs = performance.now() - t;
      zb.destroy(); rb.destroy();
      return { realMs: +realMs.toFixed(1), emptyMs: +emptyMs.toFixed(1), passes, jobs, layers: manifest.end - manifest.start };
    },
    async forwardBatch(input, n, startPos) {
      // 12-02: prompt reading speed on this device, said every 200 words
      const tRead = performance.now();
      try { return await this._forwardBatch(input, n, startPos); }
      finally {
        if (n > 1) {
          promptRead.words += n; promptRead.ms += performance.now() - tRead; promptRead.passes += 1;
          if (promptRead.words >= 200) {
            reportDiag(`prompt words read: ${promptRead.words} in ${promptRead.ms.toFixed(0)} ms (${(promptRead.ms / promptRead.words).toFixed(1)} ms a word, ${manifest.end - manifest.start} layers, ${(promptRead.words / promptRead.passes).toFixed(0)} words a piece)`);
            promptRead.words = 0; promptRead.ms = 0; promptRead.passes = 0;
          }
        }
      }
    },
    async _forwardBatch(input, n, startPos) {
      // mixture of experts on an Intel iGPU: one row per submit -- a batched MoE
      // pass is long enough there to trip the Windows GPU watchdog (device lost)
      // 11-21: 8 rows per submit for MoE everywhere else (a 1,000-token prompt took
      // ~2 minutes one row per submit on the RTX A4500)
      if (n === 1 || (MOE && MOE_ONE_ROW)) {
        const out = new Float32Array(n * H);
        for (let r = 0; r < n; r++) {
          out.set(await this.forward(input.subarray(r * H, (r + 1) * H), startPos + r), r * H);
        }
        return out;
      }
      const out = new Float32Array(n * H);
      for (let c = 0; c < n; c += MAXB) {
        const m = Math.min(MAXB, n - c);
        if (m === 1) {
          out.set(await this.forward(input.subarray(c * H, (c + 1) * H), startPos + c), c * H);
          continue;
        }
        const t0 = performance.now();
        position = startPos + c;
        device.queue.writeBuffer(x, 0, input.subarray(c * H, (c + m) * H));
        const enc = device.createCommandEncoder();
        for (let l = manifest.start; l < manifest.end; l++) runLayerBatch(l, enc, m);
        enc.copyBufferToBuffer(x, 0, readback, 0, m * H * 4);
        device.queue.submit([enc.finish()]);
        const t1 = performance.now();
        await readback.mapAsync(GPUMapMode.READ);
        timing.encode += t1 - t0;
        timing.wait += performance.now() - t1;
        timing.n += m;
        try {
          out.set(new Float32Array(readback.getMappedRange(0, m * H * 4).slice(0)), c * H);
        } finally {
          readback.unmap();
          position = startPos + c + m;
        }
      }
      return out;
    },
    // 11-25: one row per conversation (items[i] = {session, start_pos}), one pass
    // per chunk. Falls back to one conversation at a time where batching can't run.
    async forwardMulti(input, items) {
      const n = items.length;
      const out = new Float32Array(n * H);
      const one = async (i) => {
        useSession(items[i].session);
        out.set(await this.forward(input.subarray(i * H, (i + 1) * H), items[i].start_pos), i * H);
      };
      if (n === 1 || (MOE && MOE_ONE_ROW) || !multiAligned) {
        for (let i = 0; i < n; i++) await one(i);
        return out;
      }
      // never more rows at once than conversations this page keeps (each row's
      // useSession refreshes it, so evictions only take conversations outside the batch)
      const chunk = Math.max(1, Math.min(MAXB, MAX_SESSIONS));
      for (let c = 0; c < n; c += chunk) {
        const m = Math.min(chunk, n - c);
        if (m === 1) { await one(c); continue; }
        const t0 = performance.now();
        const rowsKv = [];
        for (let r = 0; r < m; r++) {
          const it = items[c + r];
          if (it.start_pos >= MAX_CTX) throw new Error('context longer than ' + MAX_CTX);
          useSession(it.session); rowsKv.push(kv);
          writeRowUniforms(r, it.start_pos);
        }
        device.queue.writeBuffer(x, 0, input.subarray(c * H, (c + m) * H));
        const enc = device.createCommandEncoder();
        for (let l = manifest.start; l < manifest.end; l++) runLayerMulti(l, enc, rowsKv);
        enc.copyBufferToBuffer(x, 0, readback, 0, m * H * 4);
        device.queue.submit([enc.finish()]);
        const t1 = performance.now();
        await readback.mapAsync(GPUMapMode.READ);
        timing.encode += t1 - t0;
        timing.wait += performance.now() - t1;
        timing.n += m;
        try {
          out.set(new Float32Array(readback.getMappedRange(0, m * H * 4).slice(0)), c * H);
        } finally {
          readback.unmap();
        }
      }
      return out;
    },
    async forward(input, startPos) {
      const t0 = performance.now();
      position = startPos;
      device.queue.writeBuffer(x, 0, input);
      const enc = device.createCommandEncoder();
      for (let l = manifest.start; l < manifest.end; l++) runLayer(l, enc);
      enc.copyBufferToBuffer(x, 0, readback, 0, H * 4);
      device.queue.submit([enc.finish()]);
      const t1 = performance.now();
      await readback.mapAsync(GPUMapMode.READ);
      timing.encode += t1 - t0;
      timing.wait += performance.now() - t1;
      timing.n += 1;
      try {
        const out = new Float32Array(readback.getMappedRange(0, H * 4).slice(0));
        return out;
      } finally {
        readback.unmap();
        position += 1;
      }
    },
    readX() { return x; },
    timing,
    adapterInfo,
    features,
    // Per matrix type: run both matvec variants on this device's real weights,
    // check they agree, keep the faster. Returns {key: {pick, r4, r8, diff}}.
    async tuneMatvec(reps = 8) {
      const L = manifest.start;
      if (gpu.get(`${L}.q`).quant === 'int4') return await tuneQ4(reps);
      const mats = { q: [h, q, QD], k: [h, k, KVD], o: [attn, proj, H],
                     gate: [h, gate, INTER], down: [act, proj, H] };
      const outBuf = device.createBuffer({ size: Math.max(QD, KVD, H, INTER) * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const result = {};
      // deterministic input so both variants see identical vectors
      for (const [buf, n] of [[h, H], [attn, QD], [act, INTER]]) {
        const v = new Float32Array(n);
        for (let i = 0; i < n; i++) v[i] = Math.sin(i * 0.37) * 0.5;
        device.queue.writeBuffer(buf, 0, v);
      }
      const runOnce = async (variant, key, src, dst, rows, times, readOut) => {
        const t = performance.now();
        const e = device.createCommandEncoder();
        const p = e.beginComputePass();
        const v = MV_VARIANTS[variant];
        p.setPipeline(v.pl);
        p.setBindGroup(0, matvec(L, key, src, dst));
        for (let i = 0; i < times; i++) p.dispatchWorkgroups(Math.ceil(rows / v.rows));
        p.end();
        if (readOut) e.copyBufferToBuffer(dst, 0, outBuf, 0, rows * 4);
        device.queue.submit([e.finish()]);
        if (readOut) {
          await outBuf.mapAsync(GPUMapMode.READ);
          const out = new Float32Array(outBuf.getMappedRange().slice(0, rows * 4));
          outBuf.unmap();
          return out;
        }
        await device.queue.onSubmittedWorkDone();
        return performance.now() - t;
      };
      for (const [key, [src, dst, rows]] of Object.entries(mats)) {
        const a = await runOnce('r4', key, src, dst, rows, 1, true);
        const b = await runOnce('r8', key, src, dst, rows, 1, true);
        let maxDiff = 0, maxRef = 1e-6;
        for (let i = 0; i < rows; i++) {
          maxDiff = Math.max(maxDiff, Math.abs(a[i] - b[i]));
          maxRef = Math.max(maxRef, Math.abs(a[i]));
        }
        const agree = maxDiff / maxRef < 1e-4;
        await runOnce('r4', key, src, dst, rows, reps, false);   // warm
        const t4 = (await runOnce('r4', key, src, dst, rows, reps, false)) / reps;
        const t8 = agree ? (await runOnce('r8', key, src, dst, rows, reps, false)) / reps : Infinity;
        const pick = t8 < t4 * 0.95 ? 'r8' : 'r4';
        mvPick[key] = pick;
        result[key] = { pick, r4: +t4.toFixed(2), r8: agree ? +t8.toFixed(2) : null,
                        rel_diff: +(maxDiff / maxRef).toExponential(1) };
      }
      mvPick.v = mvPick.k;
      mvPick.up = mvPick.gate;
      outBuf.destroy();
      return result;
    },
    // Times each kind of GPU job on its own (layer = first layer of this slice),
    // 10 repeats in one pass, minus the empty round trip. Shows which kernel
    // the per-token time actually goes to.
    async profileKernels(reps = 10) {
      const L = manifest.start;
      if (gpu.get(`${L}.q`).quant === 'int4') return {};
      const jobs = {
        rmsnorm: [pipe.rmsnorm, () => bindRms(L, 'in_norm', x, h), 1],
        matvec_q: [pipe.matvec_i8, () => matvec(L, 'q', h, q), mvGroups(QD)],
        matvec_k: [pipe.matvec_i8, () => matvec(L, 'k', h, k), mvGroups(KVD)],
        matvec_o: [pipe.matvec_i8, () => matvec(L, 'o', attn, proj), mvGroups(H)],
        matvec_gate: [pipe.matvec_i8, () => matvec(L, 'gate', h, gate), mvGroups(INTER)],
        matvec_down: [pipe.matvec_i8, () => matvec(L, 'down', act, proj), mvGroups(H)],
        rope_q: [pipe.qk_norm_rope, () => bindRope(L, 'q', q, manifest.heads), manifest.heads],
        attention: [pipe.attention, () => attnBind(L), manifest.heads],
        swiglu: [pipe.swiglu, () => swigluBind(gate, up, act), Math.ceil(INTER / 128)],
        add: [pipe.add_kernel, () => addBind(x, proj, tmp), Math.ceil(H / 128)],
      };
      const run = async (fn) => {
        const t = performance.now();
        const e = device.createCommandEncoder();
        fn(e);
        e.copyBufferToBuffer(x, 0, readback, 0, 4);
        device.queue.submit([e.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        readback.unmap();
        return performance.now() - t;
      };
      const empty = await run(() => {});
      const out = {};
      for (const [name, [pl, bind, groups]] of Object.entries(jobs)) {
        const bg = bind();
        await run((e) => { const p = e.beginComputePass(); p.setPipeline(pl);
                           p.setBindGroup(0, bg); p.dispatchWorkgroups(groups); p.end(); });
        const ms = await run((e) => {
          const p = e.beginComputePass(); p.setPipeline(pl); p.setBindGroup(0, bg);
          for (let i = 0; i < reps; i++) p.dispatchWorkgroups(groups);
          p.end();
        });
        out[name] = +((ms - empty) / reps).toFixed(2);
      }
      return out;
    },
    // Fixed cost of one GPU round trip on this device: an almost empty submit
    // plus the read-back wait, no model work. Separates "the GPU is slow at our
    // kernels" from "every submit/read-back costs N ms regardless".
    async probeOverhead(runs = 7) {
      const times = [];
      for (let i = 0; i < runs; i++) {
        const t = performance.now();
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(x, 0, readback, 0, 4);
        device.queue.submit([e.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        readback.unmap();
        times.push(performance.now() - t);
      }
      times.sort((a, b) => a - b);
      return times[Math.floor(times.length / 2)];
    },
  };
}

// ---------------------------------------------------------------------------
// Worker loop: dial out to the coordinator, answer frames.
// One WebSocket binary message == one protocol frame:
//   [u32 be json_len][u32 be blob_len][json][blob]
// iOS suspends a background tab, which stops the GPU work this device is
// responsible for. Holding a screen wake lock keeps the page (and the session)
// alive while it contributes; it must be re-acquired after a visibility change.
// A second, HTTP-based channel for the page's own failures. If a WebSocket send
// dies there is no way to report it over that same socket, so errors go here.
// Speed + memory probe for the placement planner, run BEFORE layers are
// assigned: times one layer's seven int8 matvecs at this model's sizes on random
// weights (no download needed) with both kernel variants, and reports the
// layer budget this device can hold.
// ---------------------------------------------------------------------------
// Which device is this? (2026-11-21) Everything the page can honestly read; the
// host matches it against Apple's specs for iPhones/iPads (mesh/devices.py) and
// describes everything else by what the browser reports. Nothing is guessed here.
export async function collectSignature(adapter) {
  const nav = typeof navigator !== 'undefined' ? navigator : {};
  const scr = typeof screen !== 'undefined' ? screen : {};
  const sig = { ua: (nav.userAgent || '').slice(0, 200), platform: nav.platform || '',
    touch: nav.maxTouchPoints || 0, cores: nav.hardwareConcurrency || 0,
    memory_gb: nav.deviceMemory || 0,            // Chrome/Android only, rounded, capped at 8
    w: scr.width || 0, h: scr.height || 0, dpr: (typeof devicePixelRatio !== 'undefined' && devicePixelRatio) || 1,
    avail: [scr.availWidth || 0, scr.availHeight || 0], color: scr.colorDepth || 0 };
  try {   // the notch / Dynamic Island strip (only non-zero in some display modes)
    const probe = document.createElement('div');
    probe.style.cssText = 'position:fixed;top:0;left:0;width:1px;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom);visibility:hidden';
    document.body.appendChild(probe);
    const cs = getComputedStyle(probe);
    sig.safe = [parseFloat(cs.paddingTop) || 0, parseFloat(cs.paddingBottom) || 0];
    probe.remove();
  } catch (e) {}
  try {
    const c = document.createElement('canvas'), gl = c.getContext('webgl');
    if (gl) {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      sig.webgl_renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      sig.webgl_vendor = ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
      sig.max_texture = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    }
  } catch (e) {}
  try {
    adapter = adapter || (nav.gpu && await gpuAdapter());
    if (adapter) {
      const info = adapter.info || {};
      const lim = {};
      for (const k of ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize',
                       'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX', 'maxStorageBuffersPerShaderStage',
                       'maxTextureDimension2D', 'maxBindGroups', 'minSubgroupSize', 'maxSubgroupSize']) {
        if (adapter.limits && adapter.limits[k] !== undefined) lim[k] = adapter.limits[k];
      }
      sig.gpu = { webgpu: true, vendor: info.vendor || '', architecture: info.architecture || '',
        device: info.device || '', description: info.description || '',
        features: Array.from(adapter.features || []).sort(), limits: lim };
    } else sig.gpu = { webgpu: false };
  } catch (e) { sig.gpu = { webgpu: false, error: String(e.message || e).slice(0, 80) }; }
  return sig;
}

// A short, fixed GPU workload: a timing fingerprint of the chip generation
// (higher = faster). Arbitrary units, calibrated by the host from devices a
// person has confirmed, never compared to a made-up table.
export async function gpuScore(device) {
  const code = `@group(0) @binding(0) var<storage, read_write> o: array<vec4<f32>>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
      var a = vec4<f32>(f32(g.x) * 1e-6, 0.1, 0.2, 0.3); var b = vec4<f32>(0.999, 1.0001, 0.9997, 1.0003);
      for (var i = 0u; i < 2048u; i++) { a = fma(a, b, vec4<f32>(1e-7)); b = fma(b, a, vec4<f32>(-1e-7)); }
      o[g.x] = a + b; }`;
  const N = 64 * 1024;
  const buf = device.createBuffer({ size: N * 16, usage: GPUBufferUsage.STORAGE });
  const pl = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const bg = device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
  const run = async () => {
    const t = performance.now(), e = device.createCommandEncoder(), p = e.beginComputePass();
    p.setPipeline(pl); p.setBindGroup(0, bg); p.dispatchWorkgroups(N / 64); p.end();
    device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone();
    return performance.now() - t;
  };
  await run();
  const ts = [await run(), await run(), await run()].sort((a, b) => a - b);
  buf.destroy();
  // 2 fma x 4 lanes x 2 flops x 2048 iterations per thread
  return +((N * 2048 * 16) / (ts[1] * 1e6)).toFixed(1);      // ~GFLOP/s
}

// How much GPU memory this page can really hold, before any layers download.
// Steps up 64 MB at a time to `ceilingMb` (from the device's identity), stops at
// the first out-of-memory report, frees everything after. iOS can kill a page
// without any report, so a marker is written before every step: if the page is
// killed, it reopens knowing the exact size that did it and never tries that
// size again for a day.
const SPIKE_STEP_MB = 64;
const sleepMs = (ms) => new Promise((r) => setTimeout(r, ms));
// 11-28 (Butch: "accurate ways to spike test for memory... no guessing"): browsers don't report free
// graphics memory, and reserving memory proves nothing (a 16 GB Mac "held" 48 GB in 4 seconds:
// macOS hands out memory it doesn't have, compressing or swapping it). So the test proves the
// memory itself, the same way on every device: each block is filled with random data marked with
// its number; every 1 GB the GPU adds up EVERY byte held and the page checks each block's total
// against the known answer (memory that isn't really holding the data can't pass), and that full
// read is timed: it is what generating every word does, so when memory spills to disk the read
// slows sharply and the test stops there, keeping only what read back fast.
const SUM_WG = 256, SUM_GROUPS = 1024;
const SUM_SRC = `
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
var<workgroup> part: array<u32, ${SUM_WG}>;
@compute @workgroup_size(${SUM_WG})
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>) {
  let n = arrayLength(&src);
  var s: u32 = 0u;
  var i = g.x * ${SUM_WG}u + l.x;
  loop { if (i >= n) { break; } s = s + src[i]; i = i + ${SUM_WG * SUM_GROUPS}u; }
  part[l.x] = s;
  workgroupBarrier();
  var k = ${SUM_WG / 2}u;
  loop { if (k == 0u) { break; } if (l.x < k) { part[l.x] = part[l.x] + part[l.x + k]; } workgroupBarrier(); k = k / 2u; }
  if (l.x == 0u) { out[g.x] = part[0]; }
}`;
const u32sum = (u) => { let s = 0; for (let i = 0; i < u.length; i++) s = (s + u[i]) >>> 0; return s; };
const mark = (k) => (Math.imul(k + 1, 0x9e3779b1) >>> 0);

export async function memorySpike(device, ceilingMb, say, stepMb, { ignoreKillCap = false } = {}) {
  say = say || (() => {});
  const SPIKE_STEP_MB = stepMb || 64;   // 11-25: smaller steps for small layers
  const STEP = SPIKE_STEP_MB * 1048576;
  let cap = ceilingMb, onHide = null;
  try {
    const killed = +localStorage.getItem('qm_spike') || 0;          // killed mid-test last time
    if (killed) {
      localStorage.removeItem('qm_spike');
      localStorage.setItem('qm_spike_cap', JSON.stringify({ mb: killed - 2 * SPIKE_STEP_MB, t: Date.now() }));
      say('memory test was cut off at ' + killed + ' MB last time; staying below that', 'bad');
    }
    const old = JSON.parse(localStorage.getItem('qm_spike_cap') || 'null');
    // 12-01 (live: the PC's test was capped at 4992 MB after a reload, not a crash, and the crew
    // could not form): a computer asked to test higher (the crew is short) may pass an old cap -
    // running out of graphics memory there is an error the page survives, not a killed tab
    if (old && Date.now() - old.t < 24 * 3600e3 && !ignoreKillCap) cap = Math.min(cap, old.mb);
  } catch (e) {}
  // the random data every block holds (its first word is replaced by the block's own mark)
  const noise = new Uint8Array(STEP);
  for (let i = 0; i < noise.length; i += 65536) crypto.getRandomValues(noise.subarray(i, i + 65536));
  const nu = new Uint32Array(noise.buffer);
  const base = (u32sum(nu) - nu[0]) >>> 0;
  const want = (k) => (base + mark(k)) >>> 0;
  const bufs = [];
  let ok = 0, stop = 'ceiling', bestPerGb = Infinity, lastPerGb = 0;
  const t0 = performance.now();
  let pipe = null, outBuf = null, readBuf = null;
  if (device) {
    pipe = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: SUM_SRC }), entryPoint: 'main' } });
  }
  // read back everything held: [ms per GB, all blocks correct]
  const sweep = async () => {
    const n = bufs.length;
    if (!device) {
      const ts = performance.now();
      let good = true;
      for (let k = 0; k < n; k++) { if (u32sum(new Uint32Array(bufs[k].buffer)) !== want(k)) good = false; if (k % 8 === 7) await yieldNow(); }
      return [(performance.now() - ts) / (n * SPIKE_STEP_MB / 1024), good];
    }
    const outBytes = n * SUM_GROUPS * 4;
    if (!outBuf || outBuf.size < outBytes) {
      if (outBuf) { outBuf.destroy(); readBuf.destroy(); }
      const size = Math.max(outBytes, 64 * SUM_GROUPS * 4) * 2;
      outBuf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      readBuf = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    for (let k = 0; k < n; k++) {
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: bufs[k] } },
        { binding: 1, resource: { buffer: outBuf, offset: k * SUM_GROUPS * 4, size: SUM_GROUPS * 4 } }] }));
      pass.dispatchWorkgroups(SUM_GROUPS);
    }
    pass.end();
    enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    const ts = performance.now();
    device.queue.submit([enc.finish()]);
    const read = readBuf.mapAsync(GPUMapMode.READ, 0, outBytes).then(() => true);
    if (!(await Promise.race([read, sleepMs(30000).then(() => false)]))) return [Infinity, false];
    const ms = performance.now() - ts;
    const parts = new Uint32Array(readBuf.getMappedRange(0, outBytes).slice(0));
    readBuf.unmap();
    let good = true;
    for (let k = 0; k < n; k++) if (u32sum(parts.subarray(k * SUM_GROUPS, (k + 1) * SUM_GROUPS)) !== want(k)) { good = false; break; }
    return [ms / (n * SPIKE_STEP_MB / 1024), good];
  };
  const CHECK_MB = device ? 1024 : 256;
  // 11-28 (live: the Mac fell back to WebGL2 after this test): at its real limit a Mac's
  // graphics chip may drop the whole connection instead of saying "out of memory". That IS the
  // limit: keep what the last full read proved, less one check, and stop.
  let lost = null, verified = 0;
  if (device && device.lost) device.lost.then((i) => { lost = (i && i.message) || 'lost'; });
  try {
    while (ok + SPIKE_STEP_MB <= cap) {
      if (lost) throw new Error('graphics chip connection lost: ' + lost);
      try { localStorage.setItem('qm_spike', String(ok + SPIKE_STEP_MB)); } catch (e) {}
      // 12-01: a reload or leaving the page mid-test is not a crash (a killed tab never gets pagehide)
      if (!onHide) { onHide = () => { try { localStorage.removeItem('qm_spike'); } catch (e) {} }; try { addEventListener('pagehide', onHide); } catch (e) {} }
      const k = bufs.length;
      if (!device) {
        // no WebGPU (WebGL or CPU engine): the layers live in page memory, so test that
        let b = null;
        try { b = new Uint8Array(STEP); b.set(noise); new Uint32Array(b.buffer)[0] = mark(k); } catch (e) { stop = 'out of memory'; break; }
        bufs.push(b); ok += SPIKE_STEP_MB;
        await yieldNow();
      } else {
        device.pushErrorScope('out-of-memory');
        const b = device.createBuffer({ size: STEP, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, noise);
        device.queue.writeBuffer(b, 0, new Uint32Array([mark(k)]));
        // a step the GPU never confirms ends the test with what was proven
        const done = await Promise.race([device.queue.onSubmittedWorkDone().then(() => true), sleepMs(15000).then(() => false)]);
        if (!done) { b.destroy(); stop = 'stalled'; try { device.popErrorScope().catch(() => {}); } catch (e) {} break; }
        const err = await device.popErrorScope();
        if (err) { b.destroy(); stop = 'out of memory'; break; }
        bufs.push(b); ok += SPIKE_STEP_MB;
      }
      if (ok % 256 === 0) say(`memory test: ${ok} of ${cap} MB ok`, 'muted');   // the app's ring fills
      if (ok % CHECK_MB === 0 || ok + SPIKE_STEP_MB > cap) {
        let [perGb, good] = await sweep();
        // 11-29 (live: the PC stopped at 4 GB of 18 on one slow reading): a slowdown must still be
        // there on a second reading, after a moment, before it counts
        if (good && bestPerGb < Infinity && perGb > 3 * bestPerGb && perGb * (ok / 1024) > 250) {
          await sleepMs(1500);
          const again = await sweep();
          if (again[1] && again[0] < perGb) { perGb = again[0]; good = again[1]; }
        }
        if (good && perGb < Infinity) { lastPerGb = perGb; if (ok >= CHECK_MB * 2 || ok + SPIKE_STEP_MB > cap) bestPerGb = Math.min(bestPerGb, perGb); }
        if (lost) throw new Error('graphics chip connection lost: ' + lost);
        // a slowdown also has to be long in absolute terms: a full read of a few GB takes the RTX
        // ~4 ms, so a 100 ms hiccup in Windows or Chrome looked like "10x slower" (11-29 live)
        const slow = bestPerGb < Infinity && perGb > 3 * bestPerGb && perGb * (ok / 1024) > 250;
        if (!good || slow) {
          // give back the last check's worth: that's where it stopped holding up
          const back = Math.min(bufs.length, Math.round(CHECK_MB / SPIKE_STEP_MB));
          for (let j = 0; j < back; j++) { const x = bufs.pop(); try { if (x.destroy) x.destroy(); } catch (e) {} }
          ok -= back * SPIKE_STEP_MB;
          stop = !good ? 'memory did not hold its data' : 'slowed (memory spilling past the GPU)';
          say(`memory test: ${!good ? 'data did not read back' : `reading slowed to ${perGb.toFixed(1)} ms per GB (best ${bestPerGb.toFixed(1)})`} at ${ok + back * SPIKE_STEP_MB} MB: keeping ${ok} MB`, 'muted');
          break;
        }
        verified = ok;
      }
    }
  } catch (e) {
    const was = ok;
    ok = Math.max(0, verified - CHECK_MB);
    stop = 'the graphics chip gave up (its limit)';
    say(`memory test: the graphics chip gave up at ${was} MB (${String(e.message || e).slice(0, 80)}): keeping ${ok} MB`, 'muted');
    reportDiag(`memory test: gave up at ${was} MB: ${String(e.message || e).slice(0, 160)}`);
  } finally {
    for (const b of bufs) if (b.destroy) b.destroy();
    bufs.length = 0;
    if (outBuf) { try { outBuf.destroy(); readBuf.destroy(); } catch (e) {} }
    try { localStorage.removeItem('qm_spike'); } catch (e) {}
    if (onHide) { try { removeEventListener('pagehide', onHide); } catch (e) {} }
  }
  say(`memory test: ${ok} MB held, every byte read back (${stop})`, 'ok');
  return { tested_mb: ok, ceiling_mb: cap, stop, verified: true, read_ms_per_gb: +(lastPerGb || 0).toFixed(2),
           best_read_ms_per_gb: bestPerGb < Infinity ? +bestPerGb.toFixed(2) : null, ms: Math.round(performance.now() - t0) };
}

// Time one layer of a model with dims d on this GPU (ms): the matvecs a layer
// runs, best kernel each, +12% for norms/rope/attention/adds.
export async function timeLayerOn(device, d) {
    const module = device.createShaderModule({ code: SHADER_SRC });
    const ro = { type: 'read-only-storage' };
    const bgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: ro },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: ro },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: ro },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const kinds = d.bits === 4 ? [['matvec_q4', 4]] : [['matvec_i8', 4], ['matvec_i8_r8', 8]];
    const variants = kinds.map(([entryPoint, rows]) =>
      ({ rows, pl: device.createComputePipeline({ layout, compute: { module, entryPoint } }) }));
    if (d.bits === 4) variants.push(...q4Pipelines(device, layout));   // speed = best kernel
    const H = d.hidden, QD = d.heads * d.head_dim, KVD = d.kv_heads * d.head_dim, I = d.intermediate;
    const shapes = [[QD, H], [KVD, H], [KVD, H], [H, QD], [I, H], [I, H], [H, I]];
    const maxW = Math.max(...shapes.map(([r, c]) => r * c));
    const maxV = Math.max(H, QD, I);
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const w = device.createBuffer({ size: Math.ceil(maxW / 16) * 16, usage: S });
    const sc = device.createBuffer({ size: Math.max(maxV * 4, Math.ceil(maxW / 64) * 4), usage: S });
    const xin = device.createBuffer({ size: maxV * 4, usage: S });
    const yout = device.createBuffer({ size: maxV * 4, usage: S });
    const un = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bg = device.createBindGroup({ layout: bgl, entries: [
      { binding: 0, resource: { buffer: w } }, { binding: 1, resource: { buffer: sc } },
      { binding: 2, resource: { buffer: xin } }, { binding: 3, resource: { buffer: yout } },
      { binding: 4, resource: { buffer: un } }] });
    const reps = 6;
    let total = 0;
    for (const [rows, cols] of shapes) {
      device.queue.writeBuffer(un, 0, new Uint32Array([rows, cols, 0, 0]));
      let best = Infinity;
      for (const v of variants) {
        for (let pass = 0; pass < 2; pass++) {          // first pass warms up
          const t = performance.now();
          const e = device.createCommandEncoder();
          const p = e.beginComputePass();
          p.setPipeline(v.pl); p.setBindGroup(0, bg);
          for (let i = 0; i < reps; i++) p.dispatchWorkgroups(Math.ceil(rows / v.rows));
          p.end();
          device.queue.submit([e.finish()]);
          await device.queue.onSubmittedWorkDone();
          if (pass === 1) best = Math.min(best, (performance.now() - t) / reps);
        }
      }
      total += best;
    }
    // norms, rope, attention, adds: ~12% on top of the matvecs in our profiles
    for (const b of [w, sc, xin, yout, un]) b.destroy();   // free before the memory test runs
    return total * 1.12;
}

const STEP_UP_MAX_MB = 49152;   // 11-27: a backstop only: the climb stops where the GPU says out of memory (in step with pagefleet.mjs)
export async function probeDevice(d) {
  const t0 = performance.now();
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await gpuAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  const lim0 = adapter.limits || {};
  const device = await adapter.requestDevice({ requiredLimits: { maxBufferSize: lim0.maxBufferSize,
    maxStorageBufferBindingSize: lim0.maxStorageBufferBindingSize } });
  try {
    // who am I (host matches the signature), then a timing fingerprint
    const sig = await collectSignature(adapter);
    try { sig.gpu_score = await gpuScore(device); } catch (e) { sig.gpu_score = 0; }
    let ident = null;
    try {
      const r = await fetch('/device/identify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(sig) });
      if (r.ok) ident = await r.json();
    } catch (e) {}
    if (d.say) d.say('this looks like: ' + (ident ? ident.label : 'an unknown device'), 'muted');
    const msPerLayer = await timeLayerOn(device, d);
    const ua = navigator.userAgent || '';
    const ios = /iPhone|iPad/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
    // At the end of a load the slice briefly exists several times over (page
    // buffer, checksum, saved copy, GPU upload). Measured 2026-11-16: a 606 MB
    // slice got the page killed at 605/606 MB, twice; 404 MB slices load fine.
    // Safari on iOS allows a page ~1.5 GB, so ~400 MB of layers is the cap.
    // Measured on real iPhones (WebGPU): 386 MB (8B, 2 layers) loads, 579 MB
    // (3 layers) kills the page, both before (11-16) and after (11-17) weights
    // streamed tensor by tensor, so the limit is GPU memory, not page memory.
    // A crash still teaches the host per device (mesh/fleet.py).
    // 2026-11-21: no fixed per-kind number any more. Test the memory for real,
    // up to what this device's identity says is sensible, and plan on 80% of
    // what the GPU accepted (the rest is KV cache, activations, the page).
    let ceiling = Math.min(d.spike_max_mb || 16384, (ident && ident.prior_mb) || (ios ? 512 : 2048));   // 16 GB: big desktop cards (mesh/devices.py)
    // 11-26 step-up: the browser's memory figure is a guess (Chrome versions report 8 GB on a
    // 16 GB Mac). When the crew is short, the host asks a device whose test stopped at that
    // guess (not at a real limit) to test higher. GPU memory lives in the browser's GPU
    // process: running out is an error there, not a crashed tab. Capped at STEP_UP_MAX_MB.
    if (d.ceiling_mb && !ios) ceiling = Math.min(d.spike_max_mb || STEP_UP_MAX_MB, Math.max(ceiling, Math.min(d.ceiling_mb, STEP_UP_MAX_MB)));
    // 11-27 (host-independent): a computer starts at the most it ever proved, with any host
    // (the old host remembered; a page host is any browser and starts out knowing nothing)
    if (!ios) {
      try {
        const best = JSON.parse(localStorage.getItem('qm_probe') || 'null');
        if (best && best.tested_mb > ceiling) ceiling = Math.min(d.spike_max_mb || STEP_UP_MAX_MB, STEP_UP_MAX_MB, best.tested_mb);
      } catch (e) {}
    }
    // 11-25 (Decision #180): the host says what a real share of this model needs.
    // A device whose ceiling is already below it can never carry layers, so the
    // spike only proves enough for one layer (helper jobs: checking, seeding)
    // instead of pushing toward a size that could kill the tab for nothing.
    const below = d.need_mb && ceiling < d.need_mb;
    const target = below ? Math.min(ceiling, Math.ceil((d.layer_mb || 64) * 1.3 / 0.8 / 64) * 64) : ceiling;
    if (below && d.say) d.say(`a real share of this model needs ${d.need_mb} MB; this device tops out near ${ceiling} MB, so it will help by seeding and checking`, 'muted');
    // 11-28: on its own connection to the graphics chip, so hitting the limit can't take down
    // the one the probe (and the engine after it) uses
    let mem;
    // (a fresh adapter: one adapter makes only one device; 11-28 live: "adapter is consumed")
    const spikeAd = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) || await navigator.gpu.requestAdapter();
    const spikeDev = await spikeAd.requestDevice({ requiredLimits: { maxBufferSize: spikeAd.limits.maxBufferSize,
      maxStorageBufferBindingSize: spikeAd.limits.maxStorageBufferBindingSize } });
    try { mem = await memorySpike(spikeDev, target, d.say, undefined, { ignoreKillCap: !ios && !!d.ceiling_mb }); } finally { try { spikeDev.destroy(); } catch (e) {} }
    if (below) mem.below_share = true;
    // Scout on this device (automatic, 11-21): if it holds Scout's whole small
    // model with room to spare and runs it fast enough, it will run Scout itself;
    // that memory is set aside so the crew plan does not count on it.
    let scoutLocal = null;
    try {
      const inf = await (await fetch('/scout/local/info')).json();
      if (inf.available) {
        const msL = await timeLayerOn(device, { ...d, hidden: inf.hidden, heads: inf.heads, kv_heads: inf.kv_heads,
                                                head_dim: inf.head_dim, intermediate: inf.intermediate, bits: 4 });
        const msTok = Math.round(msL * inf.layers * 1.1);
        const why = mem.tested_mb < inf.need_mb ? `it needs ${inf.need_mb} MB and this device held ${mem.tested_mb} MB`
                  : msTok > inf.max_ms_per_token ? `about ${msTok} ms per word here; Scout needs ${inf.max_ms_per_token} or less` : '';
        scoutLocal = { ok: !why, why, need_mb: inf.need_mb, ms_per_token: msTok, model: inf.model };
        if (d.say) d.say(scoutLocal.ok ? `Scout can run on this device (${inf.model}, about ${msTok} ms per word)`
                                       : `Scout will use the network: ${why}`, scoutLocal.ok ? 'ok' : 'muted');
      }
    } catch (e) { scoutLocal = null; }
    try { localStorage.setItem('qm_scout_local', JSON.stringify(scoutLocal ? { ...scoutLocal, t: Date.now() } : { ok: false, why: 'no small model on this camp' })); } catch (e) {}
    const reserve = scoutLocal && scoutLocal.ok ? scoutLocal.need_mb : 0;
    // a desktop card with a known memory size (mesh/devices.py) has its own memory
    // beyond what was tested: plan on 90% of the test there, 80% everywhere else
    const share = ident && ident.vram_gb && mem.tested_mb >= 8192 ? 0.9 : 0.8;
    const budgetMb = d.budget_mb || Math.max(0, Math.floor(mem.tested_mb * share) - reserve);
    // 11-26: kept on this device so its own hosting score uses real numbers (contribute.mjs)
    try { localStorage.setItem('qm_probe', JSON.stringify({ ms_per_layer: +msPerLayer.toFixed(2), tested_mb: mem.tested_mb, stop: mem.stop, budget_mb: budgetMb, t: Date.now() })); } catch (e) {}
    // 11-28 (Butch: "my Mac has to keep re-downloading layers every time"): which layers this
    // device has saved, so the plan can hand it the same ones again
    return { ms_per_layer: +msPerLayer.toFixed(2), budget_mb: budgetMb, mem, ident, sig_key: ident && ident.key, scout_local: scoutLocal,
             kind: ios ? 'ios' : 'desktop', probe_ms: Math.round(performance.now() - t0), saved: await savedSlices() };
  } finally {
    device.destroy();
  }
}

// ---------------------------------------------------------------------------
// CPU fallback for browsers without WebGPU (iPadOS/iOS < 26, older Safari on
// Intel Macs). Same interface as createEngine and the same maths as the WGSL
// kernels above, in plain JS. The int8 weights are read in place from the
// downloaded slice, so the layers are not copied a second time. Slower than the
// GPU; the planner measures it (probeCpu) and only uses it when it helps, which
// is mostly when the cluster is short of memory.
// Some browsers never answer a WebGPU request (11-21: Brave with Shields on read
// the card's name through WebGL, then hung forever on requestAdapter). Give it
// 8 s; no answer = no WebGPU, and the WebGL engine takes over.
const GPU_ASK_MS = 8000;
function gpuAdapter() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return Promise.resolve(null);
  return Promise.race([
    navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null),
    new Promise((r) => setTimeout(() => r(null), GPU_ASK_MS)),
  ]);
}
let gpuCheck = null;
export function hasWebGPU() {
  if (!gpuCheck) {
    gpuCheck = (async () => {
      try {
        if (typeof navigator === 'undefined' || !navigator.gpu) return false;
        return !!(await gpuAdapter());
      } catch (e) { return false; }
    })();
  }
  return gpuCheck;
}

function cpuMatvec(W, s, rows, cols, x, y) {
  for (let r = 0; r < rows; r++) {
    const o = r * cols;
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0, c = 0;
    for (; c + 3 < cols; c += 4) {
      a0 += W[o + c] * x[c]; a1 += W[o + c + 1] * x[c + 1];
      a2 += W[o + c + 2] * x[c + 2]; a3 += W[o + c + 3] * x[c + 3];
    }
    for (; c < cols; c++) a0 += W[o + c] * x[c];
    y[r] = (a0 + a1 + a2 + a3) * s[r];
  }
}

// Q4 (see matvec_q4): byte b of a row = weights 2b (low nibble) and 2b+1 (high),
// stored +8; one scale per 64 weights.
function cpuMatvecQ4(P, S, rows, cols, x, y) {
  const half = cols >> 1, ng = cols >> 6;
  for (let r = 0; r < rows; r++) {
    const o = r * half;
    let acc = 0;
    for (let g = 0; g < ng; g++) {
      let part = 0;
      const b0 = o + g * 32, x0 = g * 64;
      for (let b = 0; b < 32; b++) {
        const v = P[b0 + b], xi = x0 + 2 * b;
        part += ((v & 15) - 8) * x[xi] + ((v >> 4) - 8) * x[xi + 1];
      }
      acc += part * S[r * ng + g];
    }
    y[r] = acc;
  }
}

function cpuRms(x, w, n, eps, y) {
  let sum = 0;
  for (let i = 0; i < n; i++) sum += x[i] * x[i];
  const scale = 1 / Math.sqrt(sum / n + eps);
  for (let i = 0; i < n; i++) y[i] = x[i] * scale * w[i];
}

// Per-head RMSNorm, then RoPE (HF rotate_half pairs i, i + hd/2), in place.
function cpuNormRope(buf, w, heads, hd, position, theta) {
  const half = hd / 2;
  for (let hh = 0; hh < heads; hh++) {
    const base = hh * hd;
    let sum = 0;
    for (let i = 0; i < hd; i++) sum += buf[base + i] * buf[base + i];
    const inv = 1 / Math.sqrt(sum / hd + 1e-6);
    for (let i = 0; i < half; i++) {
      const a = buf[base + i] * inv * w[i];
      const b = buf[base + i + half] * inv * w[i + half];
      const angle = position * (1 / Math.pow(theta, (i * 2) / hd));
      const c = Math.cos(angle), sn = Math.sin(angle);
      buf[base + i] = a * c - b * sn;
      buf[base + i + half] = b * c + a * sn;
    }
  }
}

// WebGL2 matvec: the 95% of a layer's time, on the GPU of browsers that have no
// WebGPU (every Safari since iOS 15 / macOS 12). Norms, rope and attention stay
// on the CPU (tiny next to the matvecs). One fragment = four output rows; the
// int8 weights live in an RGBA8I texture laid out so neighbouring fragments read
// neighbouring texels:  texel (x = (g % WG) * 4 + k, y = floor(g / WG) * cols4 + j)
// holds weights [4j, 4j+4) of row 4g + k.  Results come back with readPixels.
const GL_VS = `#version 300 es
void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
              gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;
const GL_FS = `#version 300 es
precision highp float; precision highp int;
precision highp isampler2D; precision highp sampler2D;
uniform isampler2D W; uniform sampler2D X;
uniform int cols4; uniform int G; uniform int WG;
out vec4 o;
void main() {
  int gx = int(gl_FragCoord.x), gy = int(gl_FragCoord.y);
  int g = gy * WG + gx;
  if (g >= G) { o = vec4(0.0); return; }
  int x0 = gx * 4, y0 = gy * cols4;
  vec4 acc = vec4(0.0);
  for (int j = 0; j < cols4; j++) {
    vec4 xv = texelFetch(X, ivec2(j, 0), 0);
    int y = y0 + j;
    acc.x += dot(vec4(texelFetch(W, ivec2(x0, y), 0)), xv);
    acc.y += dot(vec4(texelFetch(W, ivec2(x0 + 1, y), 0)), xv);
    acc.z += dot(vec4(texelFetch(W, ivec2(x0 + 2, y), 0)), xv);
    acc.w += dot(vec4(texelFetch(W, ivec2(x0 + 3, y), 0)), xv);
  }
  o = acc;
}`;

// Q4 for WebGL: RGBA32UI texels hold 4 u32 = 32 weights; texel
// (x = (g % WG) * 4 + k, y = floor(g / WG) * cols32 + j) = words 4j..4j+3 of row
// 4g+k. Scales: RGBA32F texel (x = g % WG, y = floor(g / WG) * ngroups + q) =
// the 4 rows' scales for 64-weight group q.
const GL_FS_Q4 = `#version 300 es
precision highp float; precision highp int;
precision highp usampler2D; precision highp sampler2D;
uniform usampler2D W; uniform sampler2D S; uniform sampler2D X;
uniform int cols32; uniform int ngroups; uniform int G; uniform int WG;
out vec4 o;
float q4dot(uint w, vec4 a, vec4 b) {
  vec4 lo = vec4(float(w & 15u), float((w >> 4u) & 15u), float((w >> 8u) & 15u), float((w >> 12u) & 15u)) - 8.0;
  vec4 hi = vec4(float((w >> 16u) & 15u), float((w >> 20u) & 15u), float((w >> 24u) & 15u), float((w >> 28u) & 15u)) - 8.0;
  return dot(lo, a) + dot(hi, b);
}
void main() {
  int gx = int(gl_FragCoord.x), gy = int(gl_FragCoord.y);
  int g = gy * WG + gx;
  if (g >= G) { o = vec4(0.0); return; }
  int x0 = gx * 4, y0 = gy * cols32, s0 = gy * ngroups;
  vec4 acc = vec4(0.0);
  for (int j = 0; j < cols32; j++) {
    int xi = j * 8;
    vec4 a0 = texelFetch(X, ivec2(xi, 0), 0), a1 = texelFetch(X, ivec2(xi + 1, 0), 0);
    vec4 a2 = texelFetch(X, ivec2(xi + 2, 0), 0), a3 = texelFetch(X, ivec2(xi + 3, 0), 0);
    vec4 a4 = texelFetch(X, ivec2(xi + 4, 0), 0), a5 = texelFetch(X, ivec2(xi + 5, 0), 0);
    vec4 a6 = texelFetch(X, ivec2(xi + 6, 0), 0), a7 = texelFetch(X, ivec2(xi + 7, 0), 0);
    vec4 part;
    uvec4 w;
    w = texelFetch(W, ivec2(x0, y0 + j), 0);
    part.x = q4dot(w.x, a0, a1) + q4dot(w.y, a2, a3) + q4dot(w.z, a4, a5) + q4dot(w.w, a6, a7);
    w = texelFetch(W, ivec2(x0 + 1, y0 + j), 0);
    part.y = q4dot(w.x, a0, a1) + q4dot(w.y, a2, a3) + q4dot(w.z, a4, a5) + q4dot(w.w, a6, a7);
    w = texelFetch(W, ivec2(x0 + 2, y0 + j), 0);
    part.z = q4dot(w.x, a0, a1) + q4dot(w.y, a2, a3) + q4dot(w.z, a4, a5) + q4dot(w.w, a6, a7);
    w = texelFetch(W, ivec2(x0 + 3, y0 + j), 0);
    part.w = q4dot(w.x, a0, a1) + q4dot(w.y, a2, a3) + q4dot(w.z, a4, a5) + q4dot(w.w, a6, a7);
    acc += part * texelFetch(S, ivec2(gx, s0 + j / 2), 0);
  }
  o = acc;
}`;

function createGL() {
  let canvas = null;
  if (typeof OffscreenCanvas !== 'undefined') canvas = new OffscreenCanvas(1, 1);
  else if (typeof document !== 'undefined') canvas = document.createElement('canvas');
  const opts = { antialias: false, depth: false, stencil: false, alpha: false,
                 powerPreference: 'high-performance' };
  let gl = canvas && canvas.getContext('webgl2', opts);
  if (!gl && typeof document !== 'undefined') gl = document.createElement('canvas').getContext('webgl2', opts);
  if (!gl) throw new Error('no WebGL2');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('WebGL2 without float render targets');
  const sh = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('GL shader: ' + gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, GL_VS));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, GL_FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('GL link: ' + gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  gl.bindVertexArray(gl.createVertexArray());
  const loc = { W: gl.getUniformLocation(prog, 'W'), X: gl.getUniformLocation(prog, 'X'),
                cols4: gl.getUniformLocation(prog, 'cols4'), G: gl.getUniformLocation(prog, 'G'),
                WG: gl.getUniformLocation(prog, 'WG') };
  gl.uniform1i(loc.W, 0); gl.uniform1i(loc.X, 1);
  const progQ4 = gl.createProgram();
  gl.attachShader(progQ4, sh(gl.VERTEX_SHADER, GL_VS));
  gl.attachShader(progQ4, sh(gl.FRAGMENT_SHADER, GL_FS_Q4));
  gl.linkProgram(progQ4);
  if (!gl.getProgramParameter(progQ4, gl.LINK_STATUS)) throw new Error('GL link (q4): ' + gl.getProgramInfoLog(progQ4));
  gl.useProgram(progQ4);
  const locQ4 = {};
  for (const n of ['W', 'S', 'X', 'cols32', 'ngroups', 'G', 'WG']) locQ4[n] = gl.getUniformLocation(progQ4, n);
  gl.uniform1i(locQ4.W, 0); gl.uniform1i(locQ4.X, 1); gl.uniform1i(locQ4.S, 3);
  gl.useProgram(prog);
  const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  const TW = Math.min(4096, maxTex), WG = TW / 4;
  const tex = (unit) => {
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
                          [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
      gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  };
  const xTex = new Map();    // cols4 -> RGBA32F input texture (cols4 x 1)
  const outs = new Map();    // G -> { fbo, w, h, buf }
  function upload(int8, rows, cols) {
    if (rows % 4 || cols % 4) throw new Error('matrix sizes must be multiples of 4');
    const G = rows / 4, cols4 = cols / 4;
    const w = Math.min(G, WG) * 4, hgt = Math.ceil(G / WG) * cols4;
    if (w > maxTex || hgt > maxTex || cols4 > maxTex) throw new Error(`matrix ${rows}x${cols} too big for this GPU's textures (${maxTex})`);
    let data = null;
    if (int8) {
      const src = (int8.byteOffset % 4 === 0) ? new Int32Array(int8.buffer, int8.byteOffset, rows * cols4)
                                              : new Int32Array(int8.slice().buffer);
      const dst = new Int32Array(w * hgt);
      for (let g = 0; g < G; g++) {
        const xb = (g % WG) * 4, yb = Math.floor(g / WG) * cols4;
        for (let k = 0; k < 4; k++) {
          const so = (g * 4 + k) * cols4;
          let d = yb * w + xb + k;
          for (let j = 0; j < cols4; j++, d += w) dst[d] = src[so + j];
        }
      }
      data = new Int8Array(dst.buffer);
    }
    const t = tex(0);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8I, w, hgt, 0, gl.RGBA_INTEGER, gl.BYTE, data);
    if (!xTex.has(cols4)) {
      const xt = tex(1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, cols4, 1, 0, gl.RGBA, gl.FLOAT, null);
      xTex.set(cols4, xt);
    }
    if (!outs.has(G)) {
      const ow = Math.min(G, WG), oh = Math.ceil(G / WG);
      const ot = tex(2);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, ow, oh, 0, gl.RGBA, gl.FLOAT, null);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ot, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('GL float framebuffer incomplete');
      outs.set(G, { fbo, w: ow, h: oh, buf: new Float32Array(ow * oh * 4) });
    }
    const err = gl.getError();
    if (err) throw new Error('GL upload error ' + err + (err === gl.OUT_OF_MEMORY ? ' (out of GPU memory)' : ''));
    return { t, G, cols4, rows };
  }
  // shared: input texture per column count, output framebuffer per row-group count
  function ensureIO(cols4, G) {
    if (!xTex.has(cols4)) {
      const xt = tex(1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, cols4, 1, 0, gl.RGBA, gl.FLOAT, null);
      xTex.set(cols4, xt);
    }
    if (!outs.has(G)) {
      const ow = Math.min(G, WG), oh = Math.ceil(G / WG);
      const ot = tex(2);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, ow, oh, 0, gl.RGBA, gl.FLOAT, null);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ot, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('GL float framebuffer incomplete');
      outs.set(G, { fbo, w: ow, h: oh, buf: new Float32Array(ow * oh * 4) });
    }
  }
  function upload4(packed, scales, rows, cols) {
    if (rows % 4 || cols % 64) throw new Error('Q4 matrix sizes must be multiples of 4 x 64');
    const G = rows / 4, cols32 = cols / 32, ngroups = cols / 64, cols4 = cols / 4;
    const w = Math.min(G, WG) * 4, hgt = Math.ceil(G / WG) * cols32;
    const sw = Math.min(G, WG), sh2 = Math.ceil(G / WG) * ngroups;
    if (w > maxTex || hgt > maxTex || cols4 > maxTex || sh2 > maxTex) throw new Error(`matrix ${rows}x${cols} too big for this GPU's textures (${maxTex})`);
    let data = null, sdata = null;
    if (packed) {
      const words = rows * cols / 8;
      const src = (packed.byteOffset % 4 === 0) ? new Uint32Array(packed.buffer, packed.byteOffset, words)
                                                : new Uint32Array(packed.slice().buffer);
      data = new Uint32Array(w * hgt * 4);
      sdata = new Float32Array(sw * sh2 * 4);
      for (let g = 0; g < G; g++) {
        const gxx = g % WG, gyy = Math.floor(g / WG);
        for (let k = 0; k < 4; k++) {
          const r = g * 4 + k, so = r * (cols / 8);
          for (let j = 0; j < cols32; j++) {
            const d = ((gyy * cols32 + j) * w + gxx * 4 + k) * 4;
            data[d] = src[so + 4 * j]; data[d + 1] = src[so + 4 * j + 1];
            data[d + 2] = src[so + 4 * j + 2]; data[d + 3] = src[so + 4 * j + 3];
          }
          for (let q = 0; q < ngroups; q++) sdata[((gyy * ngroups + q) * sw + gxx) * 4 + k] = scales[r * ngroups + q];
        }
      }
    }
    const t = tex(0);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, w, hgt, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, data);
    const st = tex(3);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, sw, sh2, 0, gl.RGBA, gl.FLOAT, sdata);
    ensureIO(cols4, G);
    const err = gl.getError();
    if (err) throw new Error('GL upload error ' + err + (err === gl.OUT_OF_MEMORY ? ' (out of GPU memory)' : ''));
    return { t, st, G, cols4, cols32, ngroups, rows, q4: true };
  }
  function run4(hd, x, y) {
    gl.useProgram(progQ4);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, xTex.get(hd.cols4));
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, hd.cols4, 1, gl.RGBA, gl.FLOAT, x, 0);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, hd.t);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, hd.st);
    const out = outs.get(hd.G);
    gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
    gl.viewport(0, 0, out.w, out.h);
    gl.uniform1i(locQ4.cols32, hd.cols32); gl.uniform1i(locQ4.ngroups, hd.ngroups);
    gl.uniform1i(locQ4.G, hd.G); gl.uniform1i(locQ4.WG, WG);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, out.w, out.h, gl.RGBA, gl.FLOAT, out.buf);
    const b = out.buf;
    for (let r = 0; r < hd.rows; r++) y[r] = b[r];
    gl.useProgram(prog);
  }
  function run(hd, x, y, scales) {
    if (hd.q4) return run4(hd, x, y);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, xTex.get(hd.cols4));
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, hd.cols4, 1, gl.RGBA, gl.FLOAT, x, 0);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, hd.t);
    const out = outs.get(hd.G);
    gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
    gl.viewport(0, 0, out.w, out.h);
    gl.uniform1i(loc.cols4, hd.cols4); gl.uniform1i(loc.G, hd.G); gl.uniform1i(loc.WG, WG);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, out.w, out.h, gl.RGBA, gl.FLOAT, out.buf);
    const b = out.buf;
    if (scales) for (let r = 0; r < hd.rows; r++) y[r] = b[r] * scales[r];
    else for (let r = 0; r < hd.rows; r++) y[r] = b[r];
  }
  function dispose() {
    try { const e = gl.getExtension('WEBGL_lose_context'); if (e) e.loseContext(); } catch (e) {}
  }
  return { upload, upload4, run, dispose, maxTex, renderer: (() => {
    try { const d = gl.getExtension('WEBGL_debug_renderer_info');
          return d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER); }
    catch (e) { return '?'; } })() };
}

// Which engine this browser gets: WebGPU, else WebGL2, else CPU.
// ?engine=webgl|cpu in the page URL forces one (for testing).
let backendPick = null;
export function pickBackend() {
  if (!backendPick) {
    backendPick = (async () => {
      let forced = '';
      try { forced = new URLSearchParams(location.search).get('engine') || ''; } catch (e) {}
      if (['webgpu', 'webgl', 'cpu'].includes(forced)) return forced;
      if (await hasWebGPU()) return 'webgpu';
      try { createGL().dispose(); return 'webgl'; } catch (e) { return 'cpu'; }
    })();
  }
  return backendPick;
}

// probeCpu for the WebGL2 engine: one layer's seven matvecs at this model's
// sizes on GPU textures (zero weights: same work), best of 2 after a warm-up.
export async function probeWebGL(d) {
  const t0 = performance.now();
  const H = d.hidden, QD = d.heads * d.head_dim, KVD = d.kv_heads * d.head_dim, I = d.intermediate;
  const shapes = [[QD, H], [KVD, H], [KVD, H], [H, QD], [I, H], [I, H], [H, I]];
  const gl = createGL();
  try {
    let total = 0;
    const x = new Float32Array(Math.max(H, QD, I)), y = new Float32Array(Math.max(H, QD, I));
    for (const [rows, cols] of shapes) {
      const hd = d.bits === 4 ? gl.upload4(null, null, rows, cols) : gl.upload(null, rows, cols);
      const xs = x.subarray(0, cols);
      gl.run(hd, xs, y, null);                       // warm-up (compiles, allocates)
      let best = Infinity;
      for (let i = 0; i < 2; i++) {
        const t = performance.now(); gl.run(hd, xs, y, null);
        best = Math.min(best, performance.now() - t);
      }
      total += best;
      await yieldNow();
    }
    const ua = (typeof navigator !== 'undefined' && navigator.userAgent) || '';
    const ios = /iPhone|iPad/.test(ua) ||
                (/Macintosh/.test(ua) && typeof navigator !== 'undefined' && navigator.maxTouchPoints > 1);
    // + norms/rope/attention on the CPU, ~15% in the CPU engine's profile
    // Measured 2026-11-16 while WebGL still held the slice twice (page copy +
    // graphics copy): iPhones/iPads 193 MB loaded, 386 MB killed the page;
    // Intel Mac mini (8 GB, ~1.5 GB graphics memory) killed at >= 1.16 GB.
    // 11-17, streaming: iPhone WebGL still killed at 386 MB -> start at 250
    // (one 8B layer); Mac mini 900 untested. Crashes teach the host per device.
    return { ms_per_layer: +(total * 1.15).toFixed(2),
             budget_mb: d.budget_mb || (ios ? 250 : (d.desktop_budget_mb || 900)),
             kind: ios ? 'ios-webgl' : 'desktop-webgl', renderer: gl.renderer,
             probe_ms: Math.round(performance.now() - t0) };
  } finally { gl.dispose(); }
}

export async function createCpuEngine(shardUrl, opts = {}) {
  const gl = opts.backend === 'webgl' ? createGL() : null;
  const W = new Map();
  const f32 = (u8, off, n) => ((u8.byteOffset + off) % 4 === 0
    ? new Float32Array(u8.buffer, u8.byteOffset + off, n)
    : new Float32Array(u8.slice(off, off + n * 4).buffer));
  // WebGL: q/k/v (and gate/up) read the same input, so each set is uploaded
  // as ONE matrix: one draw + one read-back instead of three (two). Read-backs
  // stall the GPU; this takes a layer from 7 of them to 4.
  const FUSE = { q: 'qkv', k: 'qkv', v: 'qkv', gate: 'gu', up: 'gu' };
  const PARTS = { qkv: ['q', 'k', 'v'], gu: ['gate', 'up'] };
  const pending = new Map();      // "layer.group" -> {part: {t, u8, base}}
  const fuseUpload = (layer, group) => {
    const parts = PARTS[group].map((k) => pending.get(`${layer}.${group}`)[k]);
    const rows = parts.reduce((a, p) => a + p.t.rows, 0), cols = parts[0].t.cols;
    const q4 = parts[0].t.quant === 'int4';
    const rowBytes = q4 ? cols / 2 : cols, rowScales = q4 ? cols / 64 : 1;
    const W8 = new Uint8Array(rows * rowBytes), SC = new Float32Array(rows * rowScales);
    let r0 = 0;
    for (const { t, u8, base } of parts) {
      W8.set(u8.subarray(t.weight_offset - base, t.weight_offset - base + t.rows * rowBytes), r0 * rowBytes);
      SC.set(f32(u8, t.scale_offset - base, t.rows * rowScales), r0 * rowScales);
      r0 += t.rows;
    }
    const g = q4 ? gl.upload4(W8, SC, rows, cols)
                 : gl.upload(new Int8Array(W8.buffer), rows, cols);
    W.set(`${layer}.${group}`, { g, s: q4 ? null : SC, rows, cols });
    pending.delete(`${layer}.${group}`);
  };
  // u8 holds the slice's bytes from file offset `base` on
  const addTensor = (t, u8, base) => {
    const [layer, name] = t.key.split('.');
    if (gl && FUSE[name] && (t.quant === 'int8' || t.quant === 'int4')) {
      const key = `${layer}.${FUSE[name]}`;
      if (!pending.has(key)) pending.set(key, {});
      pending.get(key)[name] = { t, u8, base };
      if (PARTS[FUSE[name]].every((k) => pending.get(key)[k])) fuseUpload(layer, FUSE[name]);
      return;
    }
    const wo = t.weight_offset - base;
    if (t.quant === 'int8') {
      const w8 = new Int8Array(u8.buffer, u8.byteOffset + wo, t.rows * t.cols);
      const sc = f32(u8, t.scale_offset - base, t.rows);
      if (gl) W.set(t.key, { g: gl.upload(w8, t.rows, t.cols), s: sc.slice(), rows: t.rows, cols: t.cols });
      else W.set(t.key, { w: w8, s: sc, rows: t.rows, cols: t.cols });
    } else if (t.quant === 'int4') {
      const p4 = new Uint8Array(u8.buffer, u8.byteOffset + wo, t.rows * t.cols / 2);
      const sc = f32(u8, t.scale_offset - base, t.rows * t.cols / 64);
      if (name === 'egu' || name === 'edown') { W.set(t.key, { p4, s: sc, rows: t.rows, cols: t.cols }); return; }
      if (gl) W.set(t.key, { g: gl.upload4(p4, sc, t.rows, t.cols), rows: t.rows, cols: t.cols });
      else W.set(t.key, { p4, s: sc, rows: t.rows, cols: t.cols });
    } else {
      const w = f32(u8, wo, t.nbytes / 4);
      W.set(t.key, { w: gl ? w.slice() : w });
    }
  };
  // tensor by tensor while each layer streams in (WebGL fills textures; the CPU
  // keeps each tensor's own bytes and computes from them)
  const { manifest } = await loadLayers(shardUrl, { ...opts,
    regionsFor: (m) => m.tensors.map((t) => ({ start: t.weight_offset,
      end: t.weight_offset + t.nbytes, put: (v) => addTensor(t, v, t.weight_offset) })) });
  const H = manifest.hidden, HD = manifest.head_dim;
  const NH = manifest.heads, NKV = manifest.kv_heads, G = NH / NKV;
  const QD = NH * HD, KVD = NKV * HD, INTER = manifest.intermediate;
  const MAX_CTX = opts.maxCtx || 1024;
  const MAX_SESSIONS = opts.maxSessions || 4;
  const kvSets = new Map();
  const makeKv = () => {
    const m = new Map();
    for (let l = manifest.start; l < manifest.end; l++) {
      m.set(l, { k: new Float32Array(MAX_CTX * KVD), v: new Float32Array(MAX_CTX * KVD) });
    }
    return m;
  };
  // 11-25: this engine has no GPU device (WebGL/CPU); the WebGPU out-of-memory check
  // pasted here on 11-21 threw 'device is not defined' and no WebGL/CPU device could load
  let kv;
  try { kv = makeKv(); }
  catch (e) { throw new Error('no room for the conversation memory (KV cache): ' + e.message); }
  kvSets.set('chat', kv);
  function useSession(id) {
    id = id || 'chat';
    let m = kvSets.get(id);
    if (m) { kvSets.delete(id); kvSets.set(id, m); }
    else {
      while (kvSets.size >= MAX_SESSIONS) { const gone = kvSets.keys().next().value; kvSets.delete(gone); noteEvict(gone, id, kvSets); }
      m = makeKv(); kvSets.set(id, m);
    }
    kv = m;
  }
  function endSession(id) {
    const m = kvSets.get(id);
    if (m && kvSets.size > 1) { kvSets.delete(id); if (kv === m) kv = kvSets.values().next().value; }
  }
  function fork(src, dst, keep) {
    const s0 = kvSets.get(src || 'chat');
    if (!s0 || !keep) return;
    const cur = kv; useSession(dst); const d0 = kv; kv = cur;
    const n = Math.min(keep, MAX_CTX) * KVD;
    for (const [layer, c] of s0) { const d = d0.get(layer); d.k.set(c.k.subarray(0, n)); d.v.set(c.v.subarray(0, n)); }
  }
  const x = new Float32Array(H), h = new Float32Array(H), tmp = new Float32Array(H);
  // q, k, v (and gate, up) are views into one buffer so a fused matrix fills
  // them with a single write
  const qkv = new Float32Array(QD + 2 * KVD);
  const q = qkv.subarray(0, QD), k = qkv.subarray(QD, QD + KVD), v = qkv.subarray(QD + KVD);
  const attn = new Float32Array(QD), proj = new Float32Array(H);
  const gu = new Float32Array(2 * INTER);
  const gate = gu.subarray(0, INTER), up = gu.subarray(INTER);
  const scores = new Float32Array(MAX_CTX);
  let position = 0;
  const mv = (layer, key, src, dst) => {
    const t = W.get(`${layer}.${key}`);
    if (t.g) gl.run(t.g, src, dst, t.s);
    else if (t.p4) cpuMatvecQ4(t.p4, t.s, t.rows, t.cols, src, dst);
    else cpuMatvec(t.w, t.s, t.rows, t.cols, src, dst);
  };
  function runLayer(l) {
    if (position >= MAX_CTX) throw new Error('context longer than ' + MAX_CTX);
    cpuRms(x, W.get(`${l}.in_norm`).w, H, manifest.eps, h);
    if (W.has(`${l}.qkv`)) mv(l, 'qkv', h, qkv);
    else { mv(l, 'q', h, q); mv(l, 'k', h, k); mv(l, 'v', h, v); }
    cpuNormRope(q, W.get(`${l}.q_norm`).w, NH, HD, position, manifest.rope_theta);
    cpuNormRope(k, W.get(`${l}.k_norm`).w, NKV, HD, position, manifest.rope_theta);
    const cache = kv.get(l);
    cache.k.set(k, position * KVD);
    cache.v.set(v, position * KVD);
    const tEnd = position + 1, scale = 1 / Math.sqrt(HD);
    for (let kh = 0; kh < NKV; kh++) {
      const kvBase = kh * HD;
      for (let g = 0; g < G; g++) {
        const qBase = (kh * G + g) * HD;
        let mx = -3.4e38;
        for (let t = 0; t < tEnd; t++) {
          let d = 0;
          const kb = t * KVD + kvBase;
          for (let i = 0; i < HD; i++) d += q[qBase + i] * cache.k[kb + i];
          scores[t] = d * scale;
          if (scores[t] > mx) mx = scores[t];
        }
        let sum = 0;
        for (let t = 0; t < tEnd; t++) { scores[t] = Math.exp(scores[t] - mx); sum += scores[t]; }
        for (let i = 0; i < HD; i++) attn[qBase + i] = 0;
        for (let t = 0; t < tEnd; t++) {
          const p = scores[t] / sum, vb = t * KVD + kvBase;
          for (let i = 0; i < HD; i++) attn[qBase + i] += p * cache.v[vb + i];
        }
      }
    }
    mv(l, 'o', attn, proj);
    for (let i = 0; i < H; i++) tmp[i] = x[i] + proj[i];
    cpuRms(tmp, W.get(`${l}.post_norm`).w, H, manifest.eps, h);
    if (manifest.moe) { cpuMoe(l); return; }
    if (W.has(`${l}.gu`)) mv(l, 'gu', h, gu);
    else { mv(l, 'gate', h, gate); mv(l, 'up', h, up); }
    for (let i = 0; i < INTER; i++) { const g = gate[i]; gate[i] = (g / (1 + Math.exp(-g))) * up[i]; }
    mv(l, 'down', gate, proj);
    for (let i = 0; i < H; i++) x[i] = tmp[i] + proj[i];
  }
  // mixture of experts: router -> top-k -> the chosen experts' SwiGLU, weighted
  const MOE = manifest.moe;
  const mGu = MOE ? new Float32Array(2 * MOE.inter) : null;
  const mAct = MOE ? new Float32Array(MOE.inter) : null;
  const mD = new Float32Array(H), logits = MOE ? new Float32Array(MOE.experts) : null;
  function cpuMoe(l) {
    const E = MOE.experts, MI = MOE.inter, R = W.get(`${l}.router`).w;
    const egu = W.get(`${l}.egu`), edn = W.get(`${l}.edown`);
    let mx = -3.4e38;
    for (let e = 0; e < E; e++) {
      let a = 0; const b = e * H;
      for (let i = 0; i < H; i++) a += R[b + i] * h[i];
      logits[e] = a; if (a > mx) mx = a;
    }
    let tot = 0;
    for (let e = 0; e < E; e++) { logits[e] = Math.exp(logits[e] - mx); tot += logits[e]; }
    const ids = [], ws = [];
    for (let s2 = 0; s2 < MOE.top_k; s2++) {
      let best = 0, bv = -1;
      for (let e = 0; e < E; e++) if (logits[e] > bv) { bv = logits[e]; best = e; }
      ids.push(best); ws.push(bv / tot); logits[best] = -2;
    }
    if (MOE.norm_topk) { const sw = ws.reduce((a, b) => a + b, 0); for (let i = 0; i < ws.length; i++) ws[i] /= sw; }
    for (let i = 0; i < H; i++) x[i] = tmp[i];
    for (let s2 = 0; s2 < ids.length; s2++) {
      const e = ids[s2];
      const r0 = e * 2 * MI;
      cpuMatvecQ4(egu.p4.subarray(r0 * H / 2, (r0 + 2 * MI) * H / 2),
                  egu.s.subarray(r0 * H / 64, (r0 + 2 * MI) * H / 64), 2 * MI, H, h, mGu);
      for (let i = 0; i < MI; i++) { const g = mGu[i]; mAct[i] = (g / (1 + Math.exp(-g))) * mGu[MI + i]; }
      const d0 = e * H;
      cpuMatvecQ4(edn.p4.subarray(d0 * MI / 2, (d0 + H) * MI / 2),
                  edn.s.subarray(d0 * MI / 64, (d0 + H) * MI / 64), H, MI, mAct, mD);
      for (let i = 0; i < H; i++) x[i] += ws[s2] * mD[i];
    }
  }
  const timing = { n: 0, encode: 0, wait: 0 };
  return {
    kind: gl ? 'webgl' : 'cpu',
    manifest,
    dispose() { if (gl) gl.dispose(); W.clear(); kvSets.clear(); },
    get position() { return position; },
    useSession,
    fork,
    reset(session) { position = 0; if (session && session !== 'chat') endSession(session); },
    truncate(keep) { position = keep; },
    stats() { return { position, layers: manifest.layers, start: manifest.start,
                       end: manifest.end, hidden: H }; },
    async forward(input, startPos) {
      const t0 = performance.now();
      position = startPos;
      x.set(input);
      for (let l = manifest.start; l < manifest.end; l++) runLayer(l);
      timing.encode += performance.now() - t0;
      timing.n += 1;
      position += 1;
      return new Float32Array(x);
    },
    timing,
    adapterInfo: { vendor: gl ? 'webgl: ' + gl.renderer : 'cpu' },
    features: [],
  };
}

// CPU version of probeDevice: times one layer's seven int8 matvecs at this
// model's sizes (median of 3 after a warm-up that lets the JIT compile).
export async function probeCpu(d) {
  const t0 = performance.now();
  const H = d.hidden, QD = d.heads * d.head_dim, KVD = d.kv_heads * d.head_dim, I = d.intermediate;
  const shapes = [[QD, H], [KVD, H], [KVD, H], [H, QD], [I, H], [I, H], [H, I]];
  const maxW = Math.max(...shapes.map(([r, c]) => r * c));
  const maxV = Math.max(H, QD, I);
  const w = new Int8Array(maxW);
  for (let i = 0; i < maxW; i++) w[i] = ((i * 2654435761) >>> 24) - 128;
  const s = new Float32Array(maxV).fill(0.01);
  const xin = new Float32Array(maxV), yout = new Float32Array(maxV);
  for (let i = 0; i < maxV; i++) xin[i] = Math.sin(i * 0.37);
  const q4 = d.bits === 4;
  const P = q4 ? new Uint8Array(Math.ceil(maxW / 2)).fill(0x9a) : null;
  const S4 = q4 ? new Float32Array(Math.ceil(maxW / 64)).fill(0.01) : null;
  const mvx = (rows, cols) => (q4 ? cpuMatvecQ4(P, S4, rows, cols, xin, yout)
                                  : cpuMatvec(w, s, rows, cols, xin, yout));
  mvx(64, H);                                   // warm-up / JIT
  const runs = [];
  for (let rep = 0; rep < 3; rep++) {
    let total = 0;
    for (const [rows, cols] of shapes) {
      const t = performance.now();
      mvx(rows, cols);
      total += performance.now() - t;
    }
    runs.push(total);
    await yieldNow();  // let the socket breathe
  }
  runs.sort((a, b) => a - b);
  const ua = (typeof navigator !== 'undefined' && navigator.userAgent) || '';
  const ios = /iPhone|iPad/.test(ua) ||
              (/Macintosh/.test(ua) && typeof navigator !== 'undefined' && navigator.maxTouchPoints > 1);
  // norms, rope, attention, adds: small next to the matvecs at short contexts
  return { ms_per_layer: +(runs[1] * 1.05).toFixed(2), budget_mb: d.budget_mb || (ios ? 400 : (d.desktop_budget_mb || 1500)),
           kind: ios ? 'ios-cpu' : 'desktop-cpu', probe_ms: Math.round(performance.now() - t0) };
}

function reportDiag(msg) {
  if (typeof location === 'undefined') return;   // not a browser page (tests)
  // 11-28: /diag/report went to the retired old host; the page's own diagnostics carry it now
  try { (globalThis.NDC_LOG ||= []).push({ event: 'diag', msg: String(msg).slice(0, 240) }); } catch (e) {}
  const name = new URLSearchParams(location.search).get('name') || 'device';
  try {
    fetch('/diag/report?msg=' + encodeURIComponent(msg) + '&name=' +
          encodeURIComponent(name), { keepalive: true }).catch(() => {});
  } catch (e) { /* nothing more we can do */ }
}

// Keep the screen on while this device contributes: iOS drops a page's
// connection when the screen locks. Order of attempts:
//  1. the Screen Wake Lock API (Safari 16.4+), which Safari only grants after a
//     tap, so it is asked again on every tap and every time the page is visible;
//  2. where that API is missing or refused (iPadOS 17 and older, some desktop
//     Safari), a 1 px muted looping video, which keeps iOS from sleeping.
// A banner asks for one tap until one of them holds.
let awakeState = null;
function keepAwake(say) {
  if (awakeState || typeof document === 'undefined') return;
  const st = awakeState = { lock: null, video: null, banner: null, said: '' };
  const tell = (msg, cls) => { if (st.said !== msg) { st.said = msg; say(msg, cls); } };
  // Only a real wake lock counts: the hidden video did not keep iPhones awake
  // (11-17, a phone slept with it playing). The video still runs, harmlessly.
  const held = () => !!(st.lock && !st.lock.released);
  // The friends app has no banner: every tap there already asks for the lock
  // (Butch 11-21: the yellow bar blended in and wasn't needed). Bare worker pages keep it.
  const noBanner = typeof globalThis !== 'undefined' && globalThis.QM_NO_AWAKE_BANNER;
  const showBanner = (on) => {
    if (on && noBanner) return;
    if (on && !st.banner) {
      const b = st.banner = document.createElement('button');
      b.textContent = 'Tap here to keep this screen on';
      b.style.cssText = 'position:fixed;left:12px;right:12px;bottom:12px;z-index:9;padding:14px;' +
        'border:0;border-radius:12px;background:#f5a524;color:#111;font:600 16px -apple-system,system-ui,sans-serif';
      document.body.appendChild(b);
    } else if (!on && st.banner) { st.banner.remove(); st.banner = null; }
  };
  const startVideo = async () => {
    if (!st.video) {
      const v = st.video = document.createElement('video');
      v.setAttribute('playsinline', ''); v.setAttribute('muted', ''); v.muted = true;
      v.loop = true; v.src = NOSLEEP_MP4;
      v.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;opacity:0.01;pointer-events:none';
      document.body.appendChild(v);
    }
    try { await st.video.play(); return true; } catch (e) { return false; }
  };
  // Full power without browser settings (Butch 11-22: "all that should happen when you hit
  // Contribute"). Chrome never throttles, freezes or unloads a tab that is playing sound,
  // even when its window is covered (11-22: an hour-long load stall on the PC). The tone is
  // 21 kHz at -60 dBFS: above hearing, but above Chrome's -72 dBFS "silent" line. Needs a tap.
  const startAudio = async () => {
    try {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AC) return false;
      if (!st.audio) {
        const ctx = new AC();
        const osc = ctx.createOscillator(), gain = ctx.createGain();
        osc.frequency.value = Math.min(21000, ctx.sampleRate / 2 - 500);
        gain.gain.value = 0.001;
        osc.connect(gain).connect(ctx.destination); osc.start();
        st.audio = ctx;
      }
      // without a tap, resume() can wait for one forever: never let it hold up the wake lock
      if (st.audio.state !== 'running') await Promise.race([st.audio.resume(), sleepMs(800)]);
      return st.audio.state === 'running';
    } catch (e) { return false; }
  };
  const acquire = async (fromTap) => {
    // without a tap Chrome still allows sound on sites you use often; try every time
    if (fromTap || !st.audioOk) {
      const was = st.audioOk; st.audioOk = await startAudio();
      if (st.audioOk && !was) reportDiag('keep-power: audio keep-alive on (tab is never throttled)');
    }
    if (document.visibilityState !== 'visible') return;
    if ('wakeLock' in navigator && !(st.lock && !st.lock.released)) {
      try {
        st.lock = await navigator.wakeLock.request('screen');
        st.lock.addEventListener('release', () => { if (!held()) showBanner(true); });
      } catch (e) { st.lock = null; }
    }
    // Run the video too even when the lock was granted: iPhones still slept with
    // a wake lock reported as held (2026-11-16).
    const videoOk = await startVideo();
    const how = (st.lock && !st.lock.released ? 'wake lock' : '') +
                (videoOk ? (st.lock && !st.lock.released ? ' + video' : 'video') : '');
    if (st.reported !== how) { st.reported = how; reportDiag('keep-awake: ' + (how || 'NONE') + (fromTap ? ' (after tap)' : '')); }
    if (held()) {
      showBanner(false);
      tell('screen kept on (' + how + ')', 'ok');
    } else {
      showBanner(true);
      tell(fromTap ? 'could not keep the screen on: set Auto-Lock to Never while contributing'
                   : noBanner ? 'keep this screen on: tap anywhere once' : 'tap the yellow button once to keep this screen on', fromTap ? 'bad' : 'muted');
    }
  };
  document.addEventListener('click', () => acquire(true), true);
  document.addEventListener('touchend', () => acquire(true), true);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') acquire(false);
    else {
      reportDiag('tab hidden or covered' + (st.audioOk ? ' (audio keep-alive on, should keep working)' : ' (no keep-alive: may be throttled)'));
      if (!st.audioOk) say('tab in the background: still working (graphics keep full speed)', 'muted');
    }
  });
  acquire(false);
}

// 

// ---------------------------------------------------------------------------
// The worker page's life: name, stable device id, saved slices, crash report,
// connect, and reconnect when the host goes away. The HTML page calls this with
// the real browser; the device simulator (scripts/simdevice.mjs) calls it in
// Node with fakes for storage, so both run the same code.
const SLICE_TTL_MS = 24 * 60 * 60 * 1000;
const PAGE_RETRY_MS = 4000;
function friendlyName(ua, touch) {
  if (/iPad/.test(ua) || (/Macintosh/.test(ua) && touch > 1)) return 'ipad';
  if (/iPhone/.test(ua)) return 'iphone';
  if (/Android/.test(ua)) return 'android';
  if (/Macintosh/.test(ua)) return 'mac';
  if (/Windows/.test(ua)) return 'pc';
  return 'device';
}
// 11-27 (Butch's iPad held 671 MB for this site, plus 445 MB under the old home address): a
// phone or tablet keeps at most this much model data. Lending a hand must never fill a device.
const MOBILE_SAVE_CAP = 400e6;
function mobileUA() {
  const ua = navigator.userAgent || '';
  return /iPhone|iPad|Android|Mobile/i.test(ua) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(ua));
}
// a phone that runs Scout itself (11-29) keeps Scout's ~1 GB on top
export function saveCap() {
  if (!mobileUA()) return 0;
  let scout = false; try { scout = localStorage.getItem('qm_scout_phone') === 'ok'; } catch (e) {}
  return MOBILE_SAVE_CAP + (scout ? 1.2e9 : 0);
}
// least recently used pieces go first, until this site's storage is under the cap
export async function capSaved(say, cap = saveCap()) {
  if (!cap || !navigator.storage || !navigator.storage.estimate) return;
  try {
    if (((await navigator.storage.estimate()).usage || 0) <= cap) return;
    const cache = await caches.open('qwenmesh-shards-v1');
    let used = {};
    try { used = JSON.parse(localStorage.getItem('qm_used') || '{}'); } catch (e) { used = {}; }
    const at = (r) => used[new URL(r.url).pathname] || 0;
    const keys = (await cache.keys()).sort((a, b) => at(a) - at(b));
    let removed = 0;
    for (const req of keys) {
      if (((await navigator.storage.estimate()).usage || 0) <= cap) break;
      await cache.delete(req); delete used[new URL(req.url).pathname]; removed += 1;
    }
    try { localStorage.setItem('qm_used', JSON.stringify(used)); } catch (e) {}
    if (removed) say(`kept saved model data under ${Math.round(cap / 1e6)} MB on this device (removed ${removed} old piece${removed === 1 ? '' : 's'})`, 'muted');
  } catch (e) { /* no Cache API or estimate here */ }
}
export async function pruneOldSlices(say) {
  try {
    const cache = await caches.open('qwenmesh-shards-v1');
    let used = {};
    try { used = JSON.parse(localStorage.getItem('qm_used') || '{}'); } catch (e) { used = {}; }
    const now = Date.now();
    let removed = 0;
    for (const req of await cache.keys()) {
      const key = new URL(req.url).pathname;
      if (!(key in used)) { used[key] = now; continue; }
      if (now - used[key] > SLICE_TTL_MS) { await cache.delete(req); delete used[key]; removed += 1; }
    }
    try { localStorage.setItem('qm_used', JSON.stringify(used)); } catch (e) {}
    if (removed) say('removed ' + removed + ' saved slice(s) unused for a day', 'muted');
  } catch (e) { /* no Cache API here */ }
}
// Scout running on this device (automatic, 11-21): Scout's whole small model +
// its input/output layers on this GPU, the tokenizer in the page, greedy
// decoding like Scout on the host. Words never leave the device.
export async function startLocalScout({ info, say, onProgress, signal }) {
  say = say || (() => {});
  const tokMod = await import('/scout/tokenizer.js');
  const tok = tokMod.makeTokenizer(await (await fetch('/scout/tokenizer.json', signal ? { signal } : undefined)).json());
  const name = encodeURIComponent(info.path_name);
  const engine = await createEngine(`/shard?model=${name}&start=0&end=${info.layers}`,
    { onStatus: (m, c) => say('scout: ' + m, c), onProgress, signal, maxCtx: info.max_ctx, maxSessions: info.sessions || 2,
      headUrl: `/shard/head?model=${name}` });
  engine.own = true;             // the device's own Scout: never unloaded by pool changes
  engine.shared = (info.sessions || 2) > 1;   // room for a second conversation = may serve Scout's pool for friends
  let busy = false, tokens = 0, ms = 0;
  return {
    model: info.model,
    get busy() { return busy; },
    get msPerToken() { return tokens ? ms / tokens : null; },
    // messages: [{role, content}]; onText(delta) as words arrive; stop() -> true to stop
    async generate(messages, maxTokens, onText, stop) {
      if (busy) throw new Error('Scout is busy on this device');
      busy = true;
      try {
        let msgs = messages.slice(-12), ids = tok.encode(tokMod.chatPrompt(msgs));
        while (ids.length > info.max_ctx - maxTokens - 4 && msgs.length > 1) {   // drop the oldest turns
          msgs = msgs.slice(1); ids = tok.encode(tokMod.chatPrompt(msgs));
        }
        if (ids.length > info.max_ctx - maxTokens - 4) ids = ids.slice(-(info.max_ctx - maxTokens - 4));
        const step = (id, pos, want) => engine.exclusive(() => engine.step(id, pos, want));   // take turns with the pool
        for (let i = 0; i < ids.length - 1; i++) await step(ids[i], i, false);
        let next = await step(ids[ids.length - 1], ids.length - 1, true);
        const dec = tok.decoder();
        let pos = ids.length, n = 0;
        while (!info.eos.includes(next) && n < maxTokens && !(stop && stop())) {
          const t = performance.now();
          const piece = dec(next);
          if (piece) onText(piece);
          next = await step(next, pos++, true);
          ms += performance.now() - t; tokens += 1; n += 1;
        }
        return n;
      } finally { busy = false; }
    },
    engine,
    tokenizer: tok,
  };
}

export async function clearSavedSlices(say) {
  try {
    await caches.delete('qwenmesh-shards-v1');
    try { localStorage.removeItem('qm_used'); } catch (e) {}
    say('all saved layers removed from this device', 'ok');
  } catch (e) { say('could not remove saved layers: ' + e.message, 'bad'); }
}
// Copy saved layers to / from a folder (desktop Chrome). Saved layers belong to one web address,
// so the same machine on the home address and on the public site would download them twice
// (11-22: ~15 GB, ~2 h over the host's upload). Every layer is still checksummed when used.
const sliceFile = (path) => path.replace(/^\//, '').replace(/\//g, '__') + '.bin';
const slicePath = (name) => '/' + name.replace(/\.bin$/, '').replace(/__/g, '/');
export async function exportSavedSlices(say) {
  if (!window.showDirectoryPicker) { say('saving to a folder needs desktop Chrome or Edge', 'bad'); return; }
  try {
    const dir = await window.showDirectoryPicker({ mode: 'readwrite' });
    const cache = await caches.open('qwenmesh-shards-v1');
    const keys = await cache.keys();
    let n = 0, mb = 0;
    for (const req of keys) {
      const path = new URL(req.url).pathname;
      if (!path.startsWith('/shard-cache/')) continue;
      const res = await cache.match(req); if (!res) continue;
      const fh = await dir.getFileHandle(sliceFile(path), { create: true });
      const w = await fh.createWritable();
      await res.body.pipeTo(w);
      n++; mb += (await fh.getFile()).size / 1e6;
      say(`saved ${n}/${keys.length} layer files to the folder (${mb.toFixed(0)} MB)`, 'muted');
    }
    // the device's id travels with its layers: the same machine on the home address and on the
    // website stays ONE device with one set of limits (11-24: two ids, 45 vs 42 layers)
    try {
      const id = localStorage.getItem('qm_dev');
      if (id) { const w = await (await dir.getFileHandle('device_id.txt', { create: true })).createWritable(); await w.write(id); await w.close(); }
    } catch (e) {}
    say(`done: ${n} layer files (${(mb / 1000).toFixed(1)} GB) saved. Open the other address and load them from this folder.`, 'ok');
  } catch (e) { if (e && e.name !== 'AbortError') say('could not save layers: ' + e.message, 'bad'); }
}
export async function importSavedSlices(say) {
  if (!window.showDirectoryPicker) { say('loading from a folder needs desktop Chrome or Edge', 'bad'); return; }
  try {
    const dir = await window.showDirectoryPicker({ mode: 'read' });
    const cache = await caches.open('qwenmesh-shards-v1');
    let used = {}; try { used = JSON.parse(localStorage.getItem('qm_used') || '{}'); } catch (e) {}
    let n = 0, mb = 0;
    for await (const [name, h] of dir.entries()) {
      if (h.kind !== 'file' || !name.startsWith('shard-cache__') || !name.endsWith('.bin')) continue;
      const file = await h.getFile();
      const path = slicePath(name);
      await cache.put(path, new Response(file, { headers: { 'Content-Length': String(file.size) } }));
      used[path] = Date.now();      // fresh, so the day-old cleanup leaves them alone
      n++; mb += file.size / 1e6;
      say(`loaded ${n} layer files (${mb.toFixed(0)} MB)`, 'muted');
    }
    try { localStorage.setItem('qm_used', JSON.stringify(used)); } catch (e) {}
    try {                                   // same machine: take the device id it had over there
      const id = (await (await (await dir.getFileHandle('device_id.txt')).getFile()).text()).trim();
      if (/^[a-z0-9]{6,20}$/.test(id) && localStorage.getItem('qm_dev') !== id) { localStorage.setItem('qm_dev', id); say('this computer keeps its device id from the other address', 'muted'); }
    } catch (e) {}
    say(n ? `done: ${n} layer files (${(mb / 1000).toFixed(1)} GB) loaded. Tap Contribute (or reload) and the host will use them.`
          : 'no saved layer files in that folder', n ? 'ok' : 'bad');
  } catch (e) { if (e && e.name !== 'AbortError') say('could not load layers: ' + e.message, 'bad'); }
}
async function savedSlices() {
  try {
    const cache = await caches.open('qwenmesh-shards-v1');
    return (await cache.keys()).map((req) => {
      const m = new URL(req.url).pathname.match(/^\/shard-cache\/([^/]+)\/([0-9]+-[0-9]+)\//);
      return m ? decodeURIComponent(m[1]) + ':' + m[2] : null;
    }).filter(Boolean);
  } catch (e) { return []; }
}
export function startWorkerPage({ say, reload, onState, getLocalEngine }) {
  let running = false;
  const p = new URLSearchParams(location.search);
  const token = p.get('token') || '';
  const ua = (typeof navigator !== 'undefined' && navigator.userAgent) || '';
  const touch = (typeof navigator !== 'undefined' && navigator.maxTouchPoints) || 0;
  // A name typed on this device (see the page's rename box) wins, then ?name=,
  // then the host's best guess from the screen (it cannot know the exact model).
  let saved = '';
  try { saved = localStorage.getItem('qm_name') || ''; } catch (e) {}
  let name = saved || p.get('name') || 'device';
  if (name === 'device') name = friendlyName(ua, touch);
  let dev = '';
  try {
    dev = localStorage.getItem('qm_dev') || '';
    if (!dev) { dev = Math.random().toString(36).slice(2, 12); localStorage.setItem('qm_dev', dev); }
  } catch (e) { dev = 'p' + Math.random().toString(36).slice(2, 12); }
  // A slice marker left from last time means the browser killed this page while
  // it was loading those layers (a normal disconnect clears it).
  let crashed = '';
  try { crashed = localStorage.getItem('qm_loading') || ''; localStorage.removeItem('qm_loading'); } catch (e) {}
  if (crashed) say('this page was closed while loading ' + crashed + ' (probably out of memory); telling the host', 'bad');
  // A normal reload, close or navigation fires pagehide; a tab killed for memory does not. So a
  // person reloading mid-load is never learned as a crash (11-24: a reload at layer 19 cut the PC
  // from 45 layers to 19 and the crew could not load).
  try { addEventListener('pagehide', () => { try { localStorage.removeItem('qm_loading'); } catch (e) {} }); } catch (e) {}
  try {
    if (navigator.storage && navigator.storage.persist) {
      navigator.storage.persist().then((ok) => reportDiag('persistent storage: ' + ok)).catch(() => {});
    }
  } catch (e) {}
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  function go() {
    if (running) return;
    running = true;
    if (onState) onState('connecting');
    pruneOldSlices(say).then(() => capSaved(say)).then(savedSlices).then(async (have) => {
      const q = new URLSearchParams({ token, name, dev, ua: ua.slice(0, 60) });
      // 11-26: the engine this page picked; a host that remembers this device's test
      // re-tests it only when this differs (no visible tab needed to rejoin otherwise)
      try { q.set('backend', await pickBackend()); } catch (e) {}
      try {   // screen size + pixel density: the host turns it into a model name
        if (typeof screen !== 'undefined') {
          const w = Math.min(screen.width, screen.height), h = Math.max(screen.width, screen.height);
          q.set('screen', `${w}x${h}@${(typeof devicePixelRatio !== 'undefined' && devicePixelRatio) || 1}`);
        }
      } catch (e) {}
      if (have.length) q.set('have', have.join(','));
      if (crashed) { q.set('crashed', crashed); crashed = ''; }
      // 11-26: which code this page runs. A host on other code tells it to reload, and
      // device-to-device links (seeding, the chain) only join pages on the same code.
      if (typeof CODE_VERSION !== 'undefined') q.set('code', CODE_VERSION);
      const wsUrl = `${scheme}://${location.host}/ws?${q}`;
      say('connecting as ' + name + (have.length ? ' (saved: ' + have.join(', ') + ')' : ''), 'muted');
      workerMain({ shardUrl: '/shard', wsUrl, onStatus: say, getLocalEngine })
        .catch((e) => say('worker stopped: ' + e, 'bad'))
        .then((result) => {
          running = false;
          if (onState) onState('disconnected');
          if (result && result.refused) {
            say('no free seat right now; checking again in 15 s', 'muted');
            setTimeout(go, 15000);
            return;
          }
          say('host gone; reloading as soon as it is back', 'muted');
          waitForHostThenReload();
        });
    });
  }
  // Reloading (rather than redialling) means a restarted host also hands every
  // device its newest page and engine code; saved layers survive the reload.
  function waitForHostThenReload() {
    let fails = 0;
    try {
      const last = +sessionStorage.getItem('qm_last') || 0;
      fails = (Date.now() - last < 60000) ? (+sessionStorage.getItem('qm_fails') || 0) + 1 : 0;
      sessionStorage.setItem('qm_fails', String(fails));
      sessionStorage.setItem('qm_last', String(Date.now()));
    } catch (e) { fails = 0; }
    const delay = Math.min(60000, fails < 3 ? PAGE_RETRY_MS : PAGE_RETRY_MS * 2 ** (fails - 2));
    if (fails >= 3) say('failed ' + fails + ' times in a row; next try in ' + Math.round(delay / 1000) + ' s', 'bad');
    // When the host is back: same code -> just reconnect (a reload would drop
    // the screen wake lock, which iOS only grants after a tap); new code ->
    // reload to get it.
    setTimeout(function check() {
      // /friends/status first: on the internet the gate only lets the app's own
      // routes through (11-21: polling /status got 404 forever, so a phone never
      // came back after a host restart until someone reloaded it)
      fetch('/friends/status', { cache: 'no-store' })
        .then((r) => r.ok ? r : fetch('/status', { cache: 'no-store' }))
        .then((r) => { if (!r.ok) throw new Error(); return r.json(); })
        .then((s) => {
          if (s.code && typeof CODE_VERSION !== 'undefined' && s.code === CODE_VERSION) go();
          else reload();
        })
        .catch(() => setTimeout(check, PAGE_RETRY_MS));
    }, delay);
  }
  go();
  return { name, dev, go };
}

// float16 on the wire: half the bytes per hop (20 KB -> 10 KB for 14B).
const H16 = (() => { const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    t[h] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity)
         : s * (1 + m / 1024) * Math.pow(2, e - 15);
  }
  return t; })();
const _f = new Float32Array(1), _u = new Uint32Array(_f.buffer);
function toHalf(v) {
  _f[0] = v; const x = _u[0], sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 112; let m = x & 0x7fffff;
  if (e <= 0) { if (e < -10) return sign; m = (m | 0x800000) >>> (1 - e); return sign | ((m + 0x1000) >>> 13); }
  if (e >= 31) return sign | 0x7c00;
  return sign | ((e << 10) + ((m + 0x1000) >>> 13));
}

export function workerMain({ shardUrl, wsUrl, token, onStatus, getLocalEngine, connect }) {
  const say = onStatus || (() => {});
  pruneOldSlices(say).then(() => capSaved(say));       // 11-27: old and over-the-cap pieces go
  const enc = new TextEncoder();
  const dec = new TextDecoder();

  function encodeFrame(header, blob) {
    const json = enc.encode(JSON.stringify(header));
    const out = new Uint8Array(8 + json.byteLength + blob.byteLength);
    const view = new DataView(out.buffer);
    view.setUint32(0, json.byteLength);
    view.setUint32(4, blob.byteLength);
    out.set(json, 8);
    out.set(new Uint8Array(blob.buffer || blob), 8 + json.byteLength);
    return out.buffer;
  }

  function decodeFrame(buffer) {
    const view = new DataView(buffer);
    const jsonLen = view.getUint32(0);
    const blobLen = view.getUint32(4);
    const json = JSON.parse(dec.decode(new Uint8Array(buffer, 8, jsonLen)));
    const blob = new Uint8Array(buffer, 8 + jsonLen, blobLen);
    return { header: json, blob };
  }

  return new Promise((resolve, reject) => {
    // 11-26 (#184): the link to the host is anything WebSocket-shaped: the Python host's
    // WebSocket, or a WebRTC channel to a page host found through the meeting point
    const ws = connect ? connect() : new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    let engine = null;
    let scoutEngine = null;     // Scout's pool (frames tagged pool: 'scout'); may be the device's own Scout
    let helperRole = false;     // 11-25 (#180): a helper seeds slices and checks math, never carries layers
    const liveLanes = new Map(); // session -> lanes still wanted (time warp on the chain)

    // --- seeding (11-25, Decision #180) -----------------------------------------
    // Devices that carry no layers keep layer pieces in storage and hand them straight
    // to a loading device over WebRTC. The host only relays the two short connection
    // messages (offer, answer), so its upload is spent once per piece, not once per
    // device. Pieces are checked by SHA-256 on arrival like any download.
    let ice = [{ urls: 'stun:stun.cloudflare.com:3478' }];
    let seedMap = {};                  // layer -> names of devices holding it (from the host)
    const rtcAnswers = new Map();      // offer id -> resolve(answer sdp)
    const seedLinks = new Map();       // seed name -> Promise<link | null>
    const rtcOk = typeof RTCPeerConnection !== 'undefined';
    const sendSignal = (h) => { try { ws.send(encodeFrame({ op: 'rtc', ...h }, new Uint8Array(0))); } catch (e) {} };
    const gathered = (pc, ms = 3000) => new Promise((r) => {
      if (pc.iceGatheringState === 'complete') return r();
      const t = setTimeout(r, ms);
      pc.addEventListener('icegatheringstatechange', () => { if (pc.iceGatheringState === 'complete') { clearTimeout(t); r(); } });
    });
    function onSignal(h) {
      if (h.kind === 'answer') { const w = rtcAnswers.get(h.sid); if (w) w(h.sdp); }
      else if (h.kind === 'offer' && rtcOk) serveSeed(h).catch((e) => reportDiag('link from ' + h.from + ' failed: ' + e.message));
    }
    // 11-27: every link to another device belongs to THIS connection to the host; when that
    // ends (a relink, a new host) they all close, so neighbours relink to the new instance
    // instead of sending work into a page whose answers go nowhere
    const peerConns = new Set();
    ws.addEventListener('close', () => { for (const pc of peerConns) { try { pc.close(); } catch (e) {} } peerConns.clear(); });
    async function serveSeed(h) {                       // the seed's side
      const pc = new RTCPeerConnection({ iceServers: ice });
      peerConns.add(pc);
      // 12-02: the answering side of a chain link says when it fails too
      if (h.purpose === 'relay') { reportDiag('chain link from ' + h.from + ': offer arrived'); pc.addEventListener('connectionstatechange', () => { if (pc.connectionState === 'failed') reportDiag('chain link from ' + h.from + ' failed (ice ' + pc.iceConnectionState + ')'); }); }
      pc.ondatachannel = (ev) => {
        const dc = ev.channel; dc.binaryType = 'arraybuffer';
        if (h.purpose === 'relay' || dc.label === 'relay') {
          // 11-25 chain: the previous device's output arrives here and is handled
          // exactly like a frame from the host (same queue, same order)
          // 11-27: a link from another device carries ONLY the chain's work (forward frames);
          // anything else (load, seed, check, reset...) comes from the host or not at all
          dc.onmessage = (m) => {
            if (typeof m.data === 'string') return;
            try {
              const b = m.data instanceof ArrayBuffer ? m.data : m.data.buffer;
              const v = new DataView(b), jl = v.getUint32(0);
              const head = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 8, jl)));
              if (head.op !== 'forward' || head.id) { reportDiag('dropped a "' + head.op + '" frame from device ' + h.from + ' (only the chain\'s work is allowed)'); return; }
            } catch (e) { return; }
            onFrame({ data: m.data });
          };
          dc.onclose = () => { try { pc.close(); } catch (e) {} };
          return;
        }
        let q = Promise.resolve();
        dc.onmessage = (m) => {
          q = q.then(() => sendPiece(dc, JSON.parse(m.data), h.from))
               .catch((e) => { try { dc.send(JSON.stringify({ ok: false, error: e.message })); } catch (e2) {} });
        };
        dc.onclose = () => { try { pc.close(); } catch (e) {} };
      };
      await pc.setRemoteDescription({ type: 'offer', sdp: h.sdp });
      await pc.setLocalDescription(await pc.createAnswer());
      await gathered(pc);
      sendSignal({ kind: 'answer', to: h.from, sid: h.sid, sdp: pc.localDescription.sdp });
    }
    async function sendPiece(dc, req, to) {
      const cache = await caches.open('qwenmesh-shards-v1');
      const hit = await cache.match(req.key);
      if (!hit) { dc.send(JSON.stringify({ ok: false, error: 'no copy here' })); return; }
      dc.send(JSON.stringify({ ok: true }));
      const reader = hit.body.getReader();
      let sent = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        for (let o = 0; o < value.length; o += 65536) {
          while (dc.bufferedAmount > (4 << 20)) await new Promise((r) => setTimeout(r, 20));   // backpressure
          if (dc.readyState !== 'open') throw new Error('link closed');
          dc.send(value.slice(o, Math.min(o + 65536, value.length)));
        }
        sent += value.length;
      }
      try { const used = JSON.parse(localStorage.getItem('qm_used') || '{}'); used[req.key] = Date.now(); localStorage.setItem('qm_used', JSON.stringify(used)); } catch (e) {}
      say(`handed ${(sent / 1e6).toFixed(0)} MB of layers to ${to}`, 'muted');
      reportDiag(`seeded ${(sent / 1e6).toFixed(1)} MB to ${to}`);
    }
    function linkTo(name) {                             // the loading device's side
      if (!seedLinks.has(name)) seedLinks.set(name, openLink(name).catch(() => null));
      return seedLinks.get(name);
    }
    async function openLink(name) {
      const pc = new RTCPeerConnection({ iceServers: ice });
      const dc = pc.createDataChannel('layers', { ordered: true });
      dc.binaryType = 'arraybuffer';
      const sid = Math.random().toString(36).slice(2);
      await pc.setLocalDescription(await pc.createOffer());
      await gathered(pc);
      const sdp = await new Promise((r) => {
        rtcAnswers.set(sid, r); setTimeout(() => r(null), 10000);
        sendSignal({ kind: 'offer', to: name, sid, sdp: pc.localDescription.sdp });
      });
      rtcAnswers.delete(sid);
      const drop = () => { seedLinks.delete(name); try { pc.close(); } catch (e) {} };
      if (!sdp) { drop(); return null; }               // no answer: the host is used instead
      await pc.setRemoteDescription({ type: 'answer', sdp });
      const open = await new Promise((r) => { if (dc.readyState === 'open') return r(true); dc.onopen = () => r(true); setTimeout(() => r(false), 10000); });
      if (!open) { drop(); return null; }              // e.g. both behind strict routers
      let onMsg = null, busy = Promise.resolve();
      dc.onmessage = (m) => { if (onMsg) onMsg(m.data); };
      dc.onclose = () => { seedLinks.delete(name); if (onMsg) onMsg(null); };
      // one piece at a time on a link: resolves to { stream } once the seed has it
      const fetchPiece = (key, total) => {
        const turn = busy.then(() => new Promise((resolve) => {
          let got = 0, ctrl = null, stall = null, finish;
          const done = new Promise((r) => { finish = r; });
          const fail = (e) => {
            clearTimeout(stall); onMsg = null; drop();   // a broken link is not reused
            if (ctrl) { try { ctrl.error(e); } catch (x) {} } else resolve(null);
            finish();
          };
          const arm = () => { clearTimeout(stall); stall = setTimeout(() => fail(new Error('helper stalled')), 15000); };
          onMsg = (data) => {
            if (data === null) return fail(new Error('helper went away'));
            if (typeof data === 'string') {
              const j = JSON.parse(data);
              if (!j.ok) return fail(new Error('helper: ' + j.error));
              arm();
              resolve({ stream: new ReadableStream({ start(c) { ctrl = c; }, cancel() { fail(new Error('cancelled')); } }), done });
              return;
            }
            const u8 = new Uint8Array(data);
            got += u8.length; arm();
            ctrl.enqueue(u8);
            if (got >= total) { clearTimeout(stall); onMsg = null; ctrl.close(); finish(); }
          };
          arm();
          dc.send(JSON.stringify({ key }));
        }));
        busy = turn.then((x) => x && x.done).catch(() => {});
        return turn;
      };
      return { name, fetchPiece };
    }
    // 11-25 chain: a link to the next device in the chain, reused for every word
    const relayLinks = new Map();
    function relayTo(name) {
      if (!relayLinks.has(name)) relayLinks.set(name, openRelay(name).catch(() => null));
      return relayLinks.get(name);
    }
    async function openRelay(name) {
      if (!rtcOk) return null;
      const pc = new RTCPeerConnection({ iceServers: ice });
      peerConns.add(pc);
      const dc = pc.createDataChannel('relay', { ordered: true });
      dc.binaryType = 'arraybuffer';
      const sid = Math.random().toString(36).slice(2);
      await pc.setLocalDescription(await pc.createOffer());
      await gathered(pc);
      const sdp = await new Promise((r) => {
        rtcAnswers.set(sid, r); setTimeout(() => r(null), 10000);
        sendSignal({ kind: 'offer', purpose: 'relay', to: name, sid, sdp: pc.localDescription.sdp });
      });
      rtcAnswers.delete(sid);
      const drop = () => { relayLinks.delete(name); try { pc.close(); } catch (e) {} };
      // 12-02 (live: "no chain link to PC (host)" every time, never offline): say which step failed
      const cands = (d) => { const t = {}; for (const m of String(d || '').matchAll(/ typ (\w+)/g)) t[m[1]] = (t[m[1]] || 0) + 1; return JSON.stringify(t); };
      if (!sdp) { reportDiag('chain link to ' + name + ' failed: no answer in 10 s (offered ' + cands(pc.localDescription && pc.localDescription.sdp) + ')'); drop(); return null; }
      await pc.setRemoteDescription({ type: 'answer', sdp });
      const open = await new Promise((r) => { if (dc.readyState === 'open') return r(true); dc.onopen = () => r(true); setTimeout(() => r(false), 10000); });
      if (!open) { reportDiag('chain link to ' + name + ' failed: answered but never opened (ice ' + pc.iceConnectionState + ', conn ' + pc.connectionState + '; offered ' + cands(pc.localDescription.sdp) + ', they offered ' + cands(sdp) + ')'); drop(); return null; }
      dc.onclose = drop;
      reportDiag('chain link to ' + name + ' open');
      return dc;
    }
    async function fromSeeds(manifest, key) {
      if (!rtcOk) return null;
      for (const name of (seedMap[manifest.start] || [])) {
        const link = await linkTo(name);
        if (!link) continue;
        const got = await link.fetchPiece(key, manifest.bytes);
        if (got) return { stream: got.stream, name };
      }
      return null;
    }
    // a helper's job: keep these layer pieces in STORAGE (not memory) for others
    async function keepPieces(layers, onMoved) {
      const cache = await caches.open('qwenmesh-shards-v1');
      const hashOf = async (body) => {
        const h = sha256Stream(), r = body.getReader();
        for (;;) { const { done, value } = await r.read(); if (done) break; h.update(value); onMoved(value.length); }
        return h.hex();
      };
      const kept = [];
      // 12-02 (live: an iPhone's seed failed with "Internal error": iOS storage refused a write and
      // the clean-up after it threw too): storage refusing a piece stops this device keeping more;
      // what it already kept stays, and it says why instead of failing the whole seed
      for (const L of layers) {
       try {
        const url = `${shardUrl}?start=${L}&end=${L + 1}`;
        const mr = await fetch(url + '&meta=1');
        if (!mr.ok) throw new Error('shard manifest: HTTP ' + mr.status);
        const m = await mr.json();
        const key = `/shard-cache/${encodeURIComponent(m.model)}/${m.start}-${m.end}/${m.sha256}`;
        const hit = await cache.match(key);
        if (hit && await hashOf(hit.body) === m.sha256) { kept.push(L); continue; }
        try {
          const est = navigator.storage && navigator.storage.estimate ? await navigator.storage.estimate() : null;
          if (est && est.quota && est.quota - (est.usage || 0) < m.bytes * 1.2) break;    // full: keep what fits
          if (est && saveCap() && (est.usage || 0) + m.bytes > saveCap()) break;          // 11-27: a phone keeps a little
        } catch (e) {}
        for (const tryHelpers of [true, false]) {
          let body = null;
          if (tryHelpers) { const got = await fromSeeds(m, key).catch(() => null); body = got && got.stream; }
          if (!body) {
            if (tryHelpers) continue;
            // 11-27 (the old host retired): Hugging Face's copy first, the site's /shard only if none
            body = await hubStream(m).catch(() => null);
            if (!body) {
              const resp = await fetch(url);
              if (!resp.ok) throw new Error('shard download: HTTP ' + resp.status);
              body = resp.body;
            }
          }
          try {
            await cache.put(key, new Response(body, { headers: { 'Content-Type': 'application/octet-stream' } }));
            const back = await cache.match(key);
            if (back && await hashOf(back.body) === m.sha256) { kept.push(L); break; }
          } catch (e) { /* tried again from the host */ }
          try { await cache.delete(key); } catch (e) {}
          if (!tryHelpers) throw new Error(`layer ${L} failed its checksum`);
        }
        try { const used = JSON.parse(localStorage.getItem('qm_used') || '{}'); used[key] = Date.now(); localStorage.setItem('qm_used', JSON.stringify(used)); } catch (e) {}
       } catch (e) {
        const why = String(e && e.message || e).slice(0, 120);
        if (/checksum|HTTP/.test(why) && !kept.length) throw e;          // a bad download, not a full device: the host should know
        reportDiag(`stopped keeping layer pieces at layer ${L} (kept ${kept.length}): ${why}`);
        say(`storage is full here: keeping ${kept.length} layer piece${kept.length === 1 ? '' : 's'} for other devices`, 'muted');
        break;
       }
      }
      return kept;
    }

    ws.onopen = () => {
      say('connected to coordinator');
      keepAwake(say);
    };
    ws.onerror = () => { /* close handler reports */ };
    let refused = false;
    const loadAbort = new AbortController();   // a dead connection stops its download
    ws.onclose = () => {
      try { loadAbort.abort(); } catch (e) {}
      try { localStorage.removeItem('qm_loading'); } catch (e) {}   // not a crash
      if (engine && engine.dispose) { try { engine.dispose(); } catch (e) {} engine = null; }
      say('coordinator closed the connection'); resolve({ closed: true, refused });
    };

    // Keep the phone's Wi-Fi radio awake while it is generating. Between tokens
    // a device idles 200+ ms while the others work; the radio dozes and a frame
    // that arrives then waits for the next wake-up (hop overhead swung 15-200 ms
    // while bare pings took ~6.5 ms). A tiny frame every 30 ms, only within 3 s
    // of real work, keeps it awake.
    let lastWork = 0;
    const awake = setInterval(() => {
      if (ws.readyState === 1 && performance.now() - lastWork < 3000) {
        try { ws.send(encodeFrame({ op: 'tick' }, new Uint8Array(0))); } catch (e) {}
      }
    }, 100);   // 11-17: 30 ms x 5 devices = ~165 TLS frames/s for the host to unwrap
    ws.addEventListener('close', () => clearInterval(awake));

    // Heartbeat: the host sends {"op":"heartbeat"} every ~15 s. If an idle page
    // hears nothing for 45 s the connection is dead even if the phone has not
    // noticed (11-17: a Wi-Fi blip reset three devices; the host saw it, the
    // phones sat on a dead socket forever). Close it and rejoin by ourselves.
    let lastHeard = performance.now(), busy = 0;
    // 12-02: once per engine, right after its layers load and before this device says it's ready (the
    // host checks and times the crew straight after, so an "idle" moment never came on a host's own slot)
    const profileNow = async (E2) => {
      if (!E2 || !E2.profilePass || E2.profiled) return;
      E2.profiled = true;
      try {
        const r = await Promise.race([E2.exclusive ? E2.exclusive(() => E2.profilePass()) : E2.profilePass(), new Promise((_, bad) => setTimeout(() => bad(new Error('took over 5 s')), 5000))]);
        reportDiag(`gpu profile, layers ${E2.manifest.start}-${E2.manifest.end}: one word ${r.realMs} ms in ${r.passes} passes / ${r.jobs} jobs; the same jobs empty ${r.emptyMs} ms (${Math.round(100 * r.emptyMs / Math.max(0.1, r.realMs))}% of the word is the cost of launching jobs)`);
      } catch (e) { reportDiag('gpu profile failed: ' + String(e && e.message || e).slice(0, 120)); }
    };
    const watchdog = setInterval(() => {
      // the host heartbeats every 15 s even while this page loads, so 45 s of
      // silence means the connection is dead whatever the page is doing
      if (ws.readyState === 1 && performance.now() - lastHeard > 45000) {
        reportDiag('no word from the host in 45 s; reconnecting');
        say('lost touch with the host; reconnecting', 'bad');
        try { ws.close(); } catch (e) {}
      }
    }, 5000);
    ws.addEventListener('close', () => clearInterval(watchdog));
    let chain = Promise.resolve();
    ws.addEventListener('message', () => { lastHeard = performance.now(); });
    const onFrame = (event) => {
      let joinable = false;
      try {                                    // WebRTC signals: never queued behind a load
        const v = new DataView(event.data), jl = v.getUint32(0);
        if (jl < 20000) {
          const h = JSON.parse(dec.decode(new Uint8Array(event.data, 8, jl)));
          if (h.op === 'rtc') { lastHeard = performance.now(); onSignal(h); return; }
          // 11-25 time warp on the chain: the lanes still wanted for a session; words
          // from dead lanes are skipped, not computed (ahead of the queue on purpose)
          if (h.op === 'cancel') { lastHeard = performance.now(); liveLanes.set(h.session, new Set(h.live)); return; }
          // 11-30: a one-word step doesn't wait in line behind other conversations' steps: it
          // goes straight to the engine, where steps waiting at the same time run as one pass
          // (stepJoined). Live, every pass ran alone while frames were handled one at a time.
          if (h.op === 'forward' && h.n === 1) { const E = h.pool === 'scout' ? scoutEngine : engine; joinable = !!(E && E.stepJoined); }
        }
      } catch (e) { /* not a signal: the handler below reports bad frames */ }
      event.arrived = performance.now();       // per-hop timing: queue wait
      lastWork = performance.now();
      lastHeard = performance.now();
      busy += 1;
      const done = () => { busy -= 1; lastHeard = performance.now(); };
      // a step still runs after everything that arrived before it (a load, a reset, a
      // question's opening words), but nothing that arrives later waits for it
      if (joinable) { chain.then(() => handle(event)).catch((e) => say('handler: ' + e, 'bad')).finally(done); return; }
      chain = chain.then(() => handle(event)).catch((e) => say('handler: ' + e, 'bad')).finally(done);
    };
    ws.onmessage = onFrame;

    async function handle(event) {
      let header, blob;
      try {
        ({ header, blob } = decodeFrame(event.data));
      } catch (e) {
        say('bad frame: ' + e);
        return;
      }
      try {
        say('<- ' + header.op + ' #' + (header.id ?? '?'), 'muted');
        if (header.op === 'hello' && header.ok === false) {
          say('refused: ' + header.error, 'bad');
          refused = true;
          ws.close();
          return;
        }
        if (header.op === 'heartbeat') return;      // see the watchdog above
        if (header.op === 'reload') {                // 11-26: the host re-tests a device nobody can touch
          say(`the host asked this page to start fresh (${header.why || 'retry'})`, 'muted');
          reportDiag('reload asked by host: ' + (header.why || ''));
          setTimeout(() => { try { location.reload(); } catch (e) {} }, 500);
          return;
        }
        if (header.op === 'role') {                  // 11-25 (#180): what this device does for the crew
          helperRole = header.role === 'helper';
          say(helperRole ? `this device helps the crew without carrying layers (${header.why}): it keeps slices for others and checks the crew's math`
                         : 'this device can carry layers', helperRole ? 'muted' : 'ok');
          return;
        }
        if (header.op === 'ping') {
          ws.send(encodeFrame({ op: 'ping', ok: true, id: header.id }, new Uint8Array(0)));
          return;
        }
        if (header.op === 'goto') {
          // 11-26: the host sends this device to another page of the project (a test move to
          // the page-host site); only https addresses, and the page decides nothing else
          if (typeof header.url === 'string' && /^https:\/\//.test(header.url)) {
            reportDiag('moving to ' + header.url.split('?')[0]);
            setTimeout(() => { try { location.href = header.url; } catch (e) {} }, 300);
          }
          return;
        }
        if (header.op === 'hubtest') {
          // 11-26 speed test: build one layer from Hugging Face, check it, keep nothing
          (async () => {
            const out = { op: 'hubtest', id: header.id };
            try {
              const t = performance.now();
              const stream = await hubStream(header.manifest);
              if (!stream) throw new Error('no recipe for this layer');
              const h = sha256Stream(); let n = 0;
              const rd = stream.getReader();
              for (;;) { const { done, value } = await rd.read(); if (done) break; h.update(value); n += value.byteLength; }
              out.seconds = +((performance.now() - t) / 1000).toFixed(1);
              out.bytes = n;
              out.sha_ok = h.hex() === header.manifest.sha256;
            } catch (e) { out.error = String(e && e.message || e).slice(0, 200); }
            try { ws.send(encodeFrame(out, new Uint8Array(0))); } catch (e) {}
          })();
          return;
        }
        if (header.op === 'probe') {
          say('measuring this device for the planner…', 'muted');
          // 11-26: a GPU that fails its test (a Windows laptop: "DXGI_ERROR_DEVICE_REMOVED"
          // at requestDevice) left the device with nothing, at a house where nobody can
          // touch it. Retry once, then fall down the engines in the same join: WebGL2,
          // then CPU. The host re-tests a fallen-back device later (reload op).
          let be = await pickBackend(), r = null, fellBack = '';
          if (be === 'webgpu') {
            for (let attempt = 0; attempt < 2 && !r; attempt++) {
              try { r = await probeDevice({ ...header, say }); }
              catch (e) {
                reportDiag(`webgpu test failed (try ${attempt + 1} of 2): ${String(e.message || e).slice(0, 200)}`);
                if (attempt === 0) await new Promise((ok) => setTimeout(ok, 3000));
              }
            }
            if (!r) {
              fellBack = 'webgpu';
              try { createGL().dispose(); be = 'webgl'; } catch (e) { be = 'cpu'; }
              backendPick = Promise.resolve(be);     // loads and checks use the same engine
              say(`the graphics chip failed its WebGPU test: using ${be === 'webgl' ? 'WebGL2' : 'the CPU'} instead`, 'muted');
            }
          }
          if (!r) {
            try { r = be === 'webgl' ? await probeWebGL(header) : await probeCpu(header); }
            catch (e) {
              if (be !== 'webgl') throw e;
              reportDiag(`webgl test failed: ${String(e.message || e).slice(0, 200)}; using the CPU`);
              fellBack = fellBack || 'webgl'; be = 'cpu'; backendPick = Promise.resolve('cpu');
              r = await probeCpu(header);
            }
          }
          if (fellBack) r.fell_back = fellBack;
          // the host can set a memory limit per kind of device (e.g. ios-webgl)
          if (header.budgets && header.budgets[r.kind]) r.budget_mb = header.budgets[r.kind];
          // 11-27: the owner chose to lend only part of this device (all / half / a quarter)
          try { const share = +localStorage.getItem('ndc_share'); if (share > 0 && share < 1) { r.budget_mb = Math.floor(r.budget_mb * share); r.lend_share = share; } } catch (e) {}
          if (be !== 'webgpu' && header.need_mb && !r.mem) {
            // 11-25 (Decision #180): these devices had no memory test, so their limits
            // (and whether they hold a real share at all) were learned by crashing loads.
            // Tested now, in seconds, before anything downloads: up to the device's
            // ceiling, or only one layer (helper jobs) when the ceiling is already below
            // a real share. A page killed by the test reopens knowing the size.
            const ios = r.kind && r.kind.startsWith('ios');
            const ceiling = Math.min(header.spike_max_mb || 16384, ios ? 512 : 2048);
            const below = ceiling < header.need_mb;
            const step = Math.max(8, Math.min(64, 2 ** Math.round(Math.log2(Math.max(16, header.layer_mb || 128) / 2))));
            const target = below ? Math.min(ceiling, Math.ceil(header.layer_mb * 1.3 / 0.8)) : ceiling;
            const mem = await memorySpike(null, target, say, step);
            r.mem = mem;
            r.budget_mb = Math.min(r.budget_mb, Math.floor(mem.tested_mb * 0.8));
            if (mem.tested_mb < header.need_mb) {
              mem.below_share = true;
              say(`this device holds about ${mem.tested_mb} MB; a real share of this model needs ${header.need_mb} MB, so it helps by seeding and checking`, 'muted');
            }
          }
          // free storage: slices a helper device can keep for others (seeding, 11-25)
          try {
            const est = navigator.storage && navigator.storage.estimate ? await navigator.storage.estimate() : null;
            if (est && est.quota) r.storage_mb = Math.floor((est.quota - (est.usage || 0)) / 1e6);
          } catch (e) {}
          reportDiag(`probe: ${r.ms_per_layer} ms/layer, budget ${r.budget_mb} MB, ${r.kind}${r.renderer ? ' (' + r.renderer + ')' : ''}, ${r.probe_ms} ms` +
                     (r.mem ? `; memory held ${r.mem.tested_mb} of ${r.mem.ceiling_mb} MB (${r.mem.stop})` : '') + (r.ident ? '; ' + r.ident.label : ''));
          if (r.ms_per_layer) say(`speed: ${r.ms_per_layer} ms per layer` + (r.mem ? `, memory ${r.mem.tested_mb} MB` : ''), 'ok');
          ws.send(encodeFrame({ op: 'probe', ok: true, id: header.id, ...r }, new Uint8Array(0)));
          return;
        }
        if (header.op === 'hello') {
          say('assigned "' + (header.name || 'worker') + '" — layers ' +
              header.start + ':' + header.end + (header.pool === 'scout' ? ' (Scout)' : ''), 'ok');
          try {   // show the host's name for this device (iphone-4, not just iphone)
            const me = typeof document !== 'undefined' && document.getElementById('me');
            if (me && header.name) me.textContent = 'This device: ' + header.name;
          } catch (e) {}
          // Scout's pool on a device that runs Scout for itself (11-21, Butch: "that's
          // the whole point"): serve the pool from the copy already loaded, no
          // second download, no extra memory for weights.
          if (header.pool === 'scout' && getLocalEngine) {
            let shared = null;
            // Scout may still be loading here: keep the host from thinking we froze
            const ka = setInterval(() => { try { if (ws.readyState === 1) ws.send(encodeFrame({ op: 'progress', id: header.id, got: 0, total: 0 }, new Uint8Array(0))); } catch (e) {} }, 5000);
            try { shared = await getLocalEngine(header); } catch (e) { shared = null; } finally { clearInterval(ka); }
            if (shared) {
              if (scoutEngine && scoutEngine !== shared && scoutEngine.dispose && !scoutEngine.shared && !scoutEngine.own) scoutEngine.dispose();
              scoutEngine = shared;          // the crew slice (engine) stays loaded beside it
              say('layers ' + header.start + ':' + header.end + ' ready on this device (the same copy Scout uses here)', 'ok');
              await profileNow(shared);   // 12-02: the host's own slot shares Scout's engine
              ws.send(encodeFrame({ op: 'hello', ok: true, id: header.id, model: header.model,
                                    start: header.start, end: header.end, device: shared.kind || 'webgpu',
                                    hidden: shared.manifest.hidden, layers: shared.manifest.layers, shared: true, multi: true }, new Uint8Array(0)));
              return;
            }
          }
          // While the slice downloads and loads, tell the host every few seconds.
          // A connection that carries nothing for minutes gets closed somewhere
          // on the way (seen with 400 MB slices over a mesh Wi-Fi), the page
          // reloads and the download starts over.
          let lastGot = 0, lastTotal = 0;
          let lastSent = 0;
          const sendProgress = () => {
            lastSent = Date.now();
            try {
              if (ws.readyState === 1) ws.send(encodeFrame({ op: 'progress', id: header.id,
                got: lastGot, total: lastTotal }, new Uint8Array(0)));
            } catch (e) { /* the close handler deals with a dead socket */ }
          };
          const keepalive = setInterval(sendProgress, 5000);
          // Crash marker: if the browser kills this page while it loads (out of
          // memory), the marker is still there when the page reopens and is
          // reported to the host, which then gives this device fewer layers. A
          // normal disconnect clears it (see ws.onclose).
          const sliceId = `${header.model}:${header.start}-${header.end}`;
          try { localStorage.setItem('qm_loading', sliceId); } catch (e) {}
          if (header.ice) ice = header.ice;
          seedMap = header.seeds || {};
          const from = { host: 0, seeds: 0, saved: 0 };
          const onPiece = (src, bytes) => { from[src === 'host' || src === 'saved' ? src : 'seeds'] += bytes; };
          // a Scout-pool load keeps the crew slice aside and becomes scoutEngine at the end
          const crewKeep = header.pool === 'scout' ? engine : null;
          if (header.pool === 'scout') { if (scoutEngine && scoutEngine.dispose && !scoutEngine.shared && !scoutEngine.own) scoutEngine.dispose(); scoutEngine = null; }
          else if (engine && engine.dispose && !engine.shared && !engine.own) { engine.dispose(); }   // never the device's own Scout
          engine = null;
          try {
            const be = await pickBackend();
            if (be !== 'webgpu') say(be === 'webgl' ? 'no WebGPU here: using the GPU through WebGL2'
                                                    : 'no WebGPU or WebGL2 here: running layers on the CPU', 'muted');
            const make = be === 'webgpu' ? createEngine
                       : (url, o) => createCpuEngine(url, { ...o, backend: be });
            engine = await make(
              `${shardUrl}?start=${header.start}&end=${header.end}` +
                (header.shard_model ? '&model=' + encodeURIComponent(header.shard_model) : ''),   // Scout's pool
              { onStatus: say, signal: loadAbort.signal, maxCtx: header.max_ctx || undefined,
                fromSeeds, onPiece,
                // the crash marker names the layer being loaded: if the page is
                // killed, the host learns the exact count it held (layer - start)
                onLayerStart: (layer) => { try { localStorage.setItem('qm_loading', `${sliceId}@${layer}`); } catch (e) {} },
                onProgress: (got, total, saved) => {
                  lastGot = got; lastTotal = total;
                  // 11-26: also from the data itself, not only the 5 s timer: a tab in the
                  // background 5+ min gets one timer run a minute and the host (45 s) dropped it
                  if (Date.now() - lastSent > 3000) sendProgress();
                  // 11-21: reading saved layers said "downloading", which looked like a re-download
                  say(`${saved ? 'loading saved layers' : 'downloading'} ${(got / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB`);
                } });
          } catch (e) {
            try { localStorage.removeItem('qm_loading'); } catch (e2) {}   // a load error, not a crash
            if (e && e.partial) {
              // stopped on purpose before trouble: tell the host what it holds
              clearInterval(keepalive);
              engine = null;
              say(`stopped at layer ${header.start + e.proven}: ${e.why}. This device holds ${e.proven} layer${e.proven === 1 ? '' : 's'}`, 'bad');
              ws.send(encodeFrame({ op: 'hello', ok: false, id: header.id, partial: true, proven: e.proven,
                                    error: `partial:${e.proven}: ${e.why}` }, new Uint8Array(0)));
              return;
            }
            throw e;
          } finally {
            clearInterval(keepalive);
          }
          reportDiag(`ready: page open ${(performance.now() / 1000).toFixed(1)} s`);
          if (engine.kind === undefined) try {
            const info = engine.adapterInfo || {};
            const over = await engine.probeOverhead();
            reportDiag(`gpu: empty submit+readback ${over.toFixed(1)} ms (median of 7); ` +
                       `adapter ${info.vendor || '?'} ${info.architecture || ''} ${info.device || ''}; ` +
                       `features: ${['subgroups', 'shader-f16', 'timestamp-query'].map((f) =>
                         f + '=' + (engine.features.includes(f) ? 'yes' : 'no')).join(' ')}`);
          } catch (e) { reportDiag('gpu probe failed: ' + e.message); }
          if (engine.kind === undefined) try {
            const tune = await engine.tuneMatvec();
            reportDiag('matvec tune: ' + Object.entries(tune).map(([k, v]) => v.q4
              ? `${k}=${v.pick} (base ${v.base} ms -> ${v.best} ms, diff ${v.rel_diff})`
              : `${k}=${v.pick} (r4 ${v.r4} ms, r8 ${v.r8 ?? 'DISAGREES'} ms, diff ${v.rel_diff})`).join('; '));
          } catch (e) { reportDiag('matvec tune failed: ' + e.message); }
          if (engine.isMoe) try {
            const Hh = engine.manifest.hidden, inp = new Float32Array(Hh);
            for (let i = 0; i < Hh; i++) inp[i] = Math.sin(i * 0.013) * 0.7;
            const ts = [];
            for (let r = 0; r < 4; r++) { engine.reset(); const t = performance.now();
              await engine.forward(inp, 0); ts.push(performance.now() - t); }
            engine.reset();
            reportDiag('moe forward 1 row through ' + engine.manifest.layers + ' layers: ' +
                       ts.map((t) => t.toFixed(1)).join(', ') + ' ms');
          } catch (e) { reportDiag('moe forward failed: ' + e.message + ' | lost: ' + engine.lostWhy); engine.reset(); }
          if (engine.kind === undefined && engine.forwardBatch && !engine.isMoe) try {
            // batched vs per-row: same numbers? and what n rows cost vs 1
            const Hh = engine.manifest.hidden, inp = new Float32Array(8 * Hh);
            for (let i = 0; i < inp.length; i++) inp[i] = Math.sin(i * 0.013) * 0.7;
            const ms = {};
            const run = async (n) => { engine.reset(); const t = performance.now();
              const y = await engine.forwardBatch(inp.subarray(0, n * Hh), n, 0);
              ms[n] = performance.now() - t; return y; };
            for (const n of [1, 2, 4, 8]) { await run(n); await run(n); }
            const rows = new Float32Array(8 * Hh);
            engine.reset();
            for (let r = 0; r < 8; r++) rows.set(await engine.forward(inp.subarray(r * Hh, (r + 1) * Hh), r), r * Hh);
            const yb = await run(8);
            let d = 0, m = 1e-6;
            for (let i = 0; i < rows.length; i++) { d = Math.max(d, Math.abs(rows[i] - yb[i])); m = Math.max(m, Math.abs(rows[i])); }
            for (const n of [1, 2, 4, 8]) await run(n);
            engine.reset();
            reportDiag('batch bench ms: ' + [1, 2, 4, 8].map((n) => n + ' rows=' + ms[n].toFixed(1)).join(' ') +
                       `; batched vs per-row rel diff ${(d / m).toExponential(1)}`);
          } catch (e) { reportDiag('batch bench failed: ' + e.message + ' | lost: ' + (engine.lostWhy || '')); engine.reset(); }
          if (engine.kind === undefined) try {
            const prof = await engine.profileKernels();
            reportDiag('kernel ms per dispatch: ' + Object.entries(prof)
                       .map(([k, v]) => k + '=' + v).join(' '));
          } catch (e) { reportDiag('kernel profile failed: ' + e.message); }
          // the crash marker stays until here: the post-load GPU checks above
          // also use memory (11-17: the Mac mini died right after its load)
          try { localStorage.removeItem('qm_loading'); } catch (e) {}
          // the onboarding page keys its "ready" step off this exact line
          say('layers ' + header.start + ':' + header.end + ' ready on this device', 'ok');
          await profileNow(engine);
          ws.send(encodeFrame({ op: 'hello', ok: true, id: header.id, model: header.model,
                                start: header.start, end: header.end,
                                device: engine.kind || 'webgpu', hidden: engine.manifest.hidden,
                                layers: engine.manifest.layers, multi: true, from }, new Uint8Array(0)));
          if (header.pool === 'scout') { scoutEngine = engine; engine = crewKeep; return; }
          if (engine.startWarm && header.warm !== false) {
            // only within 10 s of real work: warm during answers, idle between them
            engine.startWarm(() => busy > 0, () => performance.now() - lastWork < 10000);
            reportDiag('keep-warm: on (GPU kept busy between turns while answering)');
          }
          return;
        }
        if (header.op === 'forward' && header.epoch !== undefined && header.reply_id) {
          // skip only lanes KNOWN to be dead: older than the oldest live one. A newer
          // lane than this device has heard of is live (its notice is still on the way)
          const live = liveLanes.get(header.session);
          if (live && live.size && header.epoch < Math.min(...live)) {   // rolled back: skip, tell the host
            ws.send(encodeFrame({ op: 'forward', ok: true, id: header.reply_id, skipped: true, for: header.last }, new Uint8Array(0)));
            return;
          }
        }
        if (header.op === 'forward') {
          const E = header.pool === 'scout' ? scoutEngine : engine;
          say('forward #' + header.id + ' n=' + header.n + ' at ' + header.start_pos,
              'muted');
          if (!E) throw new Error(header.pool === 'scout' ? 'no Scout layers on this device' : 'no engine');
          const tStart = performance.now();
          const queued = event.arrived ? tStart - event.arrived : 0;
          const n = header.n;
          const hidden = header.hidden;
          // The blob starts at 8 + jsonLen, which is not 4-byte aligned, so it
          // must be copied rather than viewed in place.
          const input = new Float32Array(n * hidden);
          if (header.wire === 'f16') {
            const h = new Uint16Array(n * hidden);
            new Uint8Array(h.buffer).set(blob.subarray(0, n * hidden * 2));
            for (let i = 0; i < h.length; i++) input[i] = H16[h[i]];
          } else {
            new Uint8Array(input.buffer).set(blob.subarray(0, n * hidden * 4));
          }
          let out = new Float32Array(n * hidden);
          const compute = async () => {
            if (E.useSession) E.useSession(header.session);
            if (E.forwardBatch) return await E.forwardBatch(input, n, header.start_pos);
            const o = new Float32Array(n * hidden);
            for (let row = 0; row < n; row++) {
              const slice = input.subarray(row * hidden, (row + 1) * hidden);
              o.set(await E.forward(slice, header.start_pos + row), row * hidden);
            }
            return o;
          };
          const t0 = performance.now();
          // 11-30: a one-word step joins the other conversations' steps waiting here (one pass);
          // an E shared with Scout on this device takes turns with it either way
          if (n === 1 && E.stepJoined) out = await E.stepJoined(header.session, header.start_pos, input);
          else out = E.exclusive ? await E.exclusive(compute) : await compute();
          const ms = performance.now() - t0;
          say('forward #' + header.id + ' done in ' + ms.toFixed(1) + ' ms', 'ok');
          const tm = E.timing;
          if (tm.n >= 20) {
            reportDiag(`timing over ${tm.n} passes (${E.manifest.layers} layers): ` +
                       `encode+submit ${(tm.encode / tm.n).toFixed(1)} ms, ` +
                       `gpu+readback wait ${(tm.wait / tm.n).toFixed(1)} ms per pass` +
                       // 11-30: how many one-word steps joined each pass (1.0 = none joined)
                       (E.joinedSteps && E.joinedSteps.passes ? `; steps joined ${(E.joinedSteps.joined / E.joinedSteps.passes).toFixed(2)} per pass over ${E.joinedSteps.passes} passes` : ''));
            tm.n = 0; tm.encode = 0; tm.wait = 0;
            if (E.joinedSteps) { E.joinedSteps.joined = 0; E.joinedSteps.passes = 0; }
          }
          try {
            let payload = out;
            if (header.wire === 'f16') {
              payload = new Uint16Array(out.length);
              for (let i = 0; i < out.length; i++) payload[i] = toHalf(out[i]);
            }
            const frame = encodeFrame({ op: 'forward', ok: true, id: header.id,
                                        ms: +ms.toFixed(2), position: E.position,
                                        wire: header.wire === 'f16' ? 'f16' : 'f32',
                                        // where the rest of the hop goes on this page
                                        q_ms: +queued.toFixed(1),
                                        page_ms: +(performance.now() - tStart - ms).toFixed(1) },
                                      payload);
            if (header.route && header.route.length) {
              // 11-25 chain: hand the output straight to the next device
              const next = header.route[0];
              const fwdHead = { op: 'forward', session: header.session, start_pos: header.start_pos,
                                n: header.n, hidden: header.hidden, wire: header.wire === 'f16' ? 'f16' : 'f32',
                                route: header.route.slice(1), reply_id: header.reply_id,
                                ...(header.reply_to ? { reply_to: header.reply_to } : {}),
                                ...(header.by_host ? { by_host: header.by_host } : {}), ...(header.reply_by_host ? { reply_by_host: true } : {}),
                                wan_ms: header.wan_ms || 0, id: 0, last: header.last,
                                ...(header.epoch !== undefined ? { epoch: header.epoch } : {}) };
              // 12-02 (live: a direct link into the host's own slot never opened - two devices behind one
              // home router often can't reach each other directly, while both reach the host): a hop
              // into or out of the host's own slot goes over this device's link to the host
              if (Array.isArray(header.by_host) && header.by_host.includes(next)) { ws.send(encodeFrame({ ...fwdHead, to_slot: next }, payload)); return; }
              const link = await relayTo(next);
              const fwd = encodeFrame(fwdHead, payload);
              if (!link || link.readyState !== 'open') {
                ws.send(encodeFrame({ op: 'forward', ok: false, id: header.reply_id, error: 'no chain link to ' + next }, new Uint8Array(0)));
                return;
              }
              // internet emulation: the hop takes wan_ms, but this device moves on at once
              if (header.wan_ms) setTimeout(() => { try { link.send(fwd); } catch (e) {} }, header.wan_ms);
              else link.send(fwd);
              return;
            }
            if (header.reply_id) {                // last device in the chain: answer the host
              const fin = encodeFrame({ op: 'forward', ok: true, id: header.reply_id, ms: +ms.toFixed(2),
                                        position: E.position, wire: header.wire === 'f16' ? 'f16' : 'f32' }, payload);
              // 11-27 (words stay on the asker's device, no extra trip): the asker gets the
              // chain's output straight from here; the host never sees it
              if (header.reply_to && header.reply_by_host) { ws.send(encodeFrame({ op: 'forward', ok: true, id: header.reply_id, ms: +ms.toFixed(2), position: E.position, wire: header.wire === 'f16' ? 'f16' : 'f32', to_asker: header.reply_to }, payload)); return; }
              if (header.reply_to) {
                const link = await relayTo(header.reply_to);
                if (link && link.readyState === 'open') { link.send(fin); return; }
                ws.send(encodeFrame({ op: 'forward', ok: false, id: header.reply_id, error: 'no link to the asker' }, new Uint8Array(0)));
                return;
              }
              ws.send(fin);
              return;
            }
            if (ws.readyState !== 1) {
              reportDiag('ws readyState=' + ws.readyState + ' before forward reply #' + header.id);
            }
            ws.send(frame);
          } catch (e) {
            reportDiag('forward reply #' + header.id + ' failed: ' + e.message);
            say('reply failed: ' + e.message, 'bad');
            throw e;
          }
          return;
        }
        if (header.op === 'seed') {
          // 11-25 (Decision #180): keep these layers in storage for loading devices
          if (header.ice) ice = header.ice;
          seedMap = header.seeds || {};
          // 12-02: opening this site's storage can itself fail on iOS ("Internal error"): keep nothing, say so
          try { await caches.open('qwenmesh-shards-v1'); }
          catch (e) { reportDiag('this device cannot keep layer pieces: ' + String(e && e.message || e).slice(0, 100)); ws.send(encodeFrame({ op: 'seed', ok: true, id: header.id, layers: [], have: [] }, new Uint8Array(0))); return; }
          // progress frames only when bytes moved (11-26: a stalled seed kept the host
          // waiting an hour because the keep-alive said "alive" with nothing moving)
          let moved = 0, told = -1;
          const ka = setInterval(() => { try { if (ws.readyState === 1 && moved !== told) { told = moved; ws.send(encodeFrame({ op: 'progress', id: header.id, got: moved, total: 0 }, new Uint8Array(0))); } } catch (e) {} }, 5000);
          let kept;
          try { kept = await keepPieces(header.layers || [], (n) => { moved += n; }); }
          finally { clearInterval(ka); }
          say(`keeping ${kept.length} layer piece${kept.length === 1 ? '' : 's'} for other devices`, 'ok');
          ws.send(encodeFrame({ op: 'seed', ok: true, id: header.id, layers: kept, have: await savedSlices() }, new Uint8Array(0)));
          return;
        }
        if (header.op === 'check') {
          // 11-25 (Decision #180): a helper computes a slice ONE layer at a time from
          // its own saved copies (only one layer in memory), so the host doesn't have
          // to. The crash marker names each layer: a helper killed by one layer is
          // learned at 0 and gets no more checks.
          const n = header.n, hidden = header.hidden;
          let h = new Float32Array(n * hidden);
          new Uint8Array(h.buffer).set(blob.subarray(0, n * hidden * 4));
          if (header.ice) ice = header.ice;
          if (header.seeds) seedMap = header.seeds;
          const be = await pickBackend();
          const make = be === 'webgpu' ? createEngine : (url, o) => createCpuEngine(url, { ...o, backend: be });
          let moved = 0;
          const ka = setInterval(() => { try { if (ws.readyState === 1) ws.send(encodeFrame({ op: 'progress', id: header.id, got: moved, total: 0 }, new Uint8Array(0))); } catch (e) {} }, 5000);
          say(`checking the crew's math on layers ${header.start}:${header.end}, one at a time`, 'muted');
          try {
            for (let L = header.start; L < header.end; L++) {
              try { localStorage.setItem('qm_loading', `${header.model}:${L}-${L + 1}@${L}`); } catch (e) {}
              const E = await make(`${shardUrl}?start=${L}&end=${L + 1}`, { onStatus: () => {}, maxCtx: n + 8, maxSessions: 1, fromSeeds,
                onProgress: (got) => { moved = (L - header.start) * 1e10 + got; } });
              try {
                if (E.useSession) E.useSession('check');
                const out = new Float32Array(n * hidden);
                for (let r = 0; r < n; r++) out.set(await E.forward(h.subarray(r * hidden, (r + 1) * hidden), r), r * hidden);
                h = out;
              } finally {
                try { if (E.dispose) E.dispose(); } catch (e) {}
                try { localStorage.removeItem('qm_loading'); } catch (e) {}
              }
              moved = (L - header.start + 1) * 1e10;
            }
          } finally { clearInterval(ka); }
          ws.send(encodeFrame({ op: 'check', ok: true, id: header.id, have: await savedSlices() }, h));
          return;
        }
        if (header.op === 'forward_multi') {    // 11-25: rows of several conversations in one frame
          const E = header.pool === 'scout' ? scoutEngine : engine;
          if (!E) throw new Error(header.pool === 'scout' ? 'no Scout layers on this device' : 'no engine');
          const tStart = performance.now();
          const queued = event.arrived ? tStart - event.arrived : 0;
          const items = header.items || [];
          const n = items.length, hidden = header.hidden;
          if (n !== header.n) throw new Error('forward_multi: items and rows differ');
          say('batch #' + header.id + ' ' + n + ' conversations', 'muted');
          const input = new Float32Array(n * hidden);
          if (header.wire === 'f16') {
            const hh = new Uint16Array(n * hidden);
            new Uint8Array(hh.buffer).set(blob.subarray(0, n * hidden * 2));
            for (let i = 0; i < hh.length; i++) input[i] = H16[hh[i]];
          } else {
            new Uint8Array(input.buffer).set(blob.subarray(0, n * hidden * 4));
          }
          const compute = async () => {
            if (E.forwardMulti) return await E.forwardMulti(input, items);
            const o = new Float32Array(n * hidden);      // engines without batching: one at a time
            for (let i = 0; i < n; i++) {
              if (E.useSession) E.useSession(items[i].session);
              o.set(await E.forward(input.subarray(i * hidden, (i + 1) * hidden), items[i].start_pos), i * hidden);
            }
            return o;
          };
          const t0 = performance.now();
          const out = E.exclusive ? await E.exclusive(compute) : await compute();
          const ms = performance.now() - t0;
          lastWork = performance.now();
          let payload = out;
          if (header.wire === 'f16') {
            payload = new Uint16Array(out.length);
            for (let i = 0; i < out.length; i++) payload[i] = toHalf(out[i]);
          }
          ws.send(encodeFrame({ op: 'forward_multi', ok: true, id: header.id, ms: +ms.toFixed(2),
                                wire: header.wire === 'f16' ? 'f16' : 'f32', q_ms: +queued.toFixed(1),
                                page_ms: +(performance.now() - tStart - ms).toFixed(1) }, payload));
          return;
        }
        if (header.op === 'reset') {
          if (header.session) liveLanes.delete(header.session);
          const E = header.pool === 'scout' ? scoutEngine : engine;
          if (E) E.reset(header.session);
          ws.send(encodeFrame({ op: 'reset', ok: true, id: header.id }, new Uint8Array(0)));
          return;
        }
        if (header.op === 'fork') {             // silent: no reply
          const E = header.pool === 'scout' ? scoutEngine : engine;
          if (E && E.fork) E.fork(header.src, header.dst, header.keep);
          return;
        }
        if (header.op === 'truncate') {
          const E = header.pool === 'scout' ? scoutEngine : engine;
          if (E) { if (E.useSession) E.useSession(header.session); E.truncate(header.keep); }
          ws.send(encodeFrame({ op: 'truncate', ok: true, id: header.id, positions: header.keep },
                              new Uint8Array(0)));
          return;
        }
        if (header.op === 'echo') {
          // pass-through: the activation straight back, no GPU work. Isolates
          // network + framing + page handling from compute (echo benchmark).
          const tStart = performance.now();
          const queued = event.arrived ? tStart - event.arrived : 0;
          const copy = blob.slice(0, header.bytes || blob.length);
          ws.send(encodeFrame({ op: 'echo', ok: true, id: header.id, q_ms: +queued.toFixed(1),
                                page_ms: +(performance.now() - tStart).toFixed(2) }, copy));
          return;
        }
        if (header.op === 'stats') {
          ws.send(encodeFrame({ op: 'stats', ok: true, id: header.id,
                                stats: engine ? engine.stats() : {} },
                              new Uint8Array(0)));
          return;
        }
        ws.send(encodeFrame({ op: header.op, ok: false, id: header.id, error: 'unknown op',
                              code: 'bad_request' }, new Uint8Array(0)));
      } catch (e) {
        say('error handling ' + header.op + ': ' + e.message);
        // a step on the chain answers to the asker's reply id (the host passes it on)
        if (header.reply_id && header.op === 'forward') {
          ws.send(encodeFrame({ op: 'forward', ok: false, id: header.reply_id, error: String(e.message) }, new Uint8Array(0)));
          return;
        }
        ws.send(encodeFrame({ op: header.op, ok: false, id: header.id,
                              error: String(e.message) },
                            new Uint8Array(0)));
      }
    }
  });
}
"""

SELFTEST_PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nodatacentersjustfriends — GPU block parity</title>
<style>
 :root { color-scheme: dark; }
 body { font: 15px/1.5 -apple-system, system-ui, sans-serif; margin: 0;
        background: #0e1116; color: #e6e9ef; }
 main { max-width: 780px; margin: 0 auto; padding: 24px 20px 60px; }
 h1 { font-size: 18px; margin: 0 0 6px; }
 p.sub { color: #8b94a7; margin: 0 0 18px; }
 pre { background: #151a22; border: 1px solid #242a35; border-radius: 10px;
       padding: 14px; white-space: pre-wrap; }
 .ok { color: #6ee7a8; } .bad { color: #ff8080; } .muted { color: #8b94a7; }
</style></head>
<body><main>
<h1>GPU parity — Qwen3 block(s) on this device</h1>
<p class="sub">Runs one decoder block on this device's GPU and compares the result
with torch on the coordinator. Nothing leaves the machine except the numbers.</p>
<pre id="log">starting…</pre>
<script type="module">
import { createEngine } from '/shader.js';
const el = document.getElementById('log');
const lines = [];
const say = (s, cls) => { lines.push(cls ? `<span class="${cls}">${s}</span>` : s);
                          el.innerHTML = lines.join('\\n'); };
const params = new URLSearchParams(location.search);
const START = Number(params.get('start') || 0);
// Phones: start with a few layers. 28 layers is a 442 MB download and the tab
// can be killed for memory before it finishes.
const END = Number(params.get('end') || 4);
const payload = { start: START, end: END, ua: navigator.userAgent };
payload.console = [];
const origError = console.error.bind(console);
console.error = (...args) => { payload.console.push(args.map(String).join(' '));
                               origError(...args); };
window.addEventListener('unhandledrejection', (e) => {
  payload.console.push('unhandled: ' + e.reason);
});

async function main() {
  say(`requesting layers ${START}:${END}…`);
  const engine = await createEngine(`/shard?start=${START}&end=${END}`, {
    onProgress: (got, total) => {
      const pct = total ? Math.floor((got / total) * 100) : 0;
      say(`downloading shard: ${(got / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB (${pct}%)`);
    },
  });
  say('shard loaded: ' + (engine.manifest.bytes / 1e6).toFixed(1) + ' MB, ' +
      engine.manifest.layers + ' layer(s)', 'ok');
  if (END < 28) {
    say('next: all 28 layers at <a href="/gpu/selftest?start=0&end=28">' +
        '/gpu/selftest?start=0&end=28</a> (442 MB — needs a few hundred MB of GPU ' +
        'memory)', 'muted');
  }
  const test = await (await fetch('/gpu/case')).json();
  const input = new Float32Array(test.input);

  say('running layer 0, position 0…');
  const t0 = performance.now();
  const out = await engine.forward(input, 0);
  const ms0 = performance.now() - t0;
  let norm = 0;
  for (const v of out) norm += v * v;
  norm = Math.sqrt(norm);
  payload.outputNorm = norm;
  say('forward returned ' + out.length + ' values, |x| = ' + norm.toFixed(4),
      norm > 0 ? 'ok' : 'bad');
  if (payload.console.length) say(payload.console.join('\\n'), 'bad');

  // a few more tokens exercise the KV cache and rope positions
  const t1 = performance.now();
  for (let p = 1; p < 4; p++) await engine.forward(input, p);
  const ms = (performance.now() - t1) / 3;
  payload.ms = +ms0.toFixed(2);
  payload.ms_steady = +ms.toFixed(2);
  say('timing: first token ' + ms0.toFixed(1) + ' ms, then ' + ms.toFixed(1) +
      ' ms/token (1 layer)', ms > 0 ? 'ok' : 'muted');

  payload.output = Array.from(out);
  const r = await fetch('/gpu/report', { method: 'POST',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
  const verdict = await r.json();
  if (!r.ok) { say('parity check failed: ' + JSON.stringify(verdict), 'bad'); return; }
  const q = verdict.quantized, f = verdict.float32;
  say('vs int8 torch   max_abs=' + q.max_abs.toExponential(2) +
      '  rel_l2=' + q.relative_l2.toExponential(2) +
      '  cos=' + q.cosine.toFixed(6), q.relative_l2 < 1e-3 ? 'ok' : 'bad');
  say('vs float32 torch max_abs=' + f.max_abs.toExponential(2) +
      '  rel_l2=' + f.relative_l2.toExponential(2) +
      '  cos=' + f.cosine.toFixed(6), 'muted');
}
main().catch(e => { say('FAILED: ' + e.message, 'bad');
                    payload.error = String(e);
                    fetch('/gpu/report', { method: 'POST',
                      headers: {'Content-Type': 'application/json'},
                      body: JSON.stringify(payload) }).catch(() => {}); });
</script>
</main></body></html>
"""
