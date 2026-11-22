"""Browser capability probe: can this device run a Qwen block in WebGPU?

Served at /probe by `mesh web`. It answers three questions that decide whether a
phone can be a worker without any signed app:

  1. Is WebGPU available, and on what adapter?
  2. How large a storage buffer can it allocate (the model-shard limit)?
  3. How fast is a float32 matvec, in GB/s (the decode bottleneck)?

The page posts a JSON report back to /probe/report, so the coordinator's terminal
records what each device can actually do.
"""

PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nodatacentersjustfriends — device probe</title>
<style>
 :root { color-scheme: dark; }
 body { font: 15px/1.5 -apple-system, system-ui, sans-serif; margin: 0;
        background: #0e1116; color: #e6e9ef; }
 main { max-width: 720px; margin: 0 auto; padding: 24px 20px 60px; }
 h1 { font-size: 19px; margin: 0 0 4px; }
 p.sub { color: #8b94a7; margin: 0 0 20px; }
 pre { background: #151a22; border: 1px solid #242a35; border-radius: 10px;
       padding: 14px; overflow-x: auto; white-space: pre-wrap; }
 .ok { color: #6ee7a8; } .bad { color: #ff8080; } .muted { color: #8b94a7; }
</style></head>
<body><main>
<h1>Nodatacentersjustfriends — device probe</h1>
<p class="sub">Tests WebGPU, memory ceiling and matvec speed. Nothing is uploaded
except the numbers below.</p>
<pre id="log">starting…</pre>
<script type="module">
const logEl = document.getElementById('log');
const lines = [];
function log(s, cls) {
  lines.push(cls ? `<span class="${cls}">${s}</span>` : s);
  logEl.innerHTML = lines.join('\\n');
}
const report = { userAgent: navigator.userAgent, time: new Date().toISOString() };
const role_client = 'client';   // can open the chat UI today
const role_worker = 'worker';   // can run layers — needs the WGSL kernels

const shader = `
struct Params { rows: u32, cols: u32 };
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wg.x;
  var acc = 0.0;
  let base = row * p.cols;
  for (var i = lid.x; i < p.cols; i = i + 64u) {
    acc = acc + w[base + i] * x[i];
  }
  partial[lid.x] = acc;
  workgroupBarrier();
  var stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { partial[lid.x] = partial[lid.x] + partial[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lid.x == 0u) { y[row] = partial[0]; }
}
`;

async function main() {
  if (!navigator.gpu) {
    log('WebGPU: NOT available in this browser', 'bad');
    report.webgpu = false;
    return finish();
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    log('WebGPU: adapter request failed', 'bad');
    report.webgpu = false;
    return finish();
  }
  const device = await adapter.requestDevice();
  device.addEventListener('uncapturederror', (e) => {
    log('GPU error: ' + e.error.message, 'bad');
    report.gpuError = String(e.error.message).slice(0, 300);
  });
  const info = adapter.info || {};
  report.webgpu = true;
  report.adapter = {
    vendor: info.vendor || '', architecture: info.architecture || '',
    device: info.device || '', description: info.description || '',
  };
  log('WebGPU: available', 'ok');
  log('adapter: ' + JSON.stringify(report.adapter));

  const L = adapter.limits;
  report.limits = {
    maxBufferSize: L.maxBufferSize,
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
  };
  log('max buffer: ' + (L.maxBufferSize / 1e6).toFixed(0) + ' MB, ' +
      'max binding: ' + (L.maxStorageBufferBindingSize / 1e6).toFixed(0) + ' MB');

  // ---- how much can we actually allocate? --------------------------------
  const allocs = [];
  for (const mb of [64, 128, 256, 512, 1024, 2048]) {
    try {
      const buf = device.createBuffer({ size: mb * 1024 * 1024,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      allocs.push({ mb, ok: true });
      buf.destroy();
    } catch (e) {
      allocs.push({ mb, ok: false, error: String(e).slice(0, 120) });
      break;
    }
  }
  report.allocations = allocs;
  const maxOk = allocs.filter(a => a.ok).map(a => a.mb).pop() || 0;
  log('largest storage buffer allocated: ' + maxOk + ' MB', maxOk >= 512 ? 'ok' : 'bad');
  report.maxAllocMb = maxOk;

  // ---- correctness on a tiny matrix --------------------------------------
  const module = device.createShaderModule({ code: shader });
  const info2 = await module.getCompilationInfo();
  for (const m of info2.messages) {
    log('shader ' + m.type + ': ' + m.message, m.type === 'error' ? 'bad' : 'muted');
  }
  let pipeline;
  try {
    pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  } catch (e) {
    log('pipeline creation failed: ' + e, 'bad');
    report.error = 'pipeline: ' + String(e);
    return finish();
  }
  async function matvec(w, x, rows, cols) {
    const wb = device.createBuffer({ size: w.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(wb, 0, w);
    const xb = device.createBuffer({ size: x.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(xb, 0, x);
    const yb = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const pb = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(pb, 0, new Uint32Array([rows, cols]));
    const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [{binding:0,resource:{buffer:wb}},{binding:1,resource:{buffer:xb}},
                {binding:2,resource:{buffer:yb}},{binding:3,resource:{buffer:pb}}] });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(rows); pass.end();
    const read = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(yb, 0, read, 0, rows * 4);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    for (const b of [wb, xb, yb, pb, read]) b.destroy();
    return out;
  }

  const rows = 64, cols = 64;
  const w = new Float32Array(rows * cols);
  for (let i = 0; i < w.length; i++) w[i] = Math.sin(i * 0.37) * 0.5;
  const x = new Float32Array(cols);
  for (let i = 0; i < cols; i++) x[i] = Math.cos(i * 0.11);
  log('running correctness check…');
  let gpu;
  try {
    device.pushErrorScope('validation');
    gpu = await matvec(w, x, rows, cols);
    const err = await device.popErrorScope();
    if (err) { log('validation error: ' + err.message, 'bad'); report.error = err.message; return finish(); }
  } catch (e) {
    log('matvec failed: ' + e, 'bad');
    report.error = String(e);
    return finish();
  }
  let worst = 0;
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let c = 0; c < cols; c++) acc += w[r * cols + c] * x[c];
    worst = Math.max(worst, Math.abs(acc - gpu[r]));
  }
  report.matvecMaxError = worst;
  log('matvec correctness: max error ' + worst.toExponential(2),
      worst < 1e-4 ? 'ok' : 'bad');

  await post({ ...report, stage: 'limits' });

  // ---- throughput: 1024x1024 f32 matvec, repeated ------------------------
  const R = 1024, C = 1024;
  const W = new Float32Array(R * C);
  for (let i = 0; i < W.length; i++) W[i] = (i % 17) * 0.01;
  const X = new Float32Array(C).fill(0.5);
  const iterations = 3;
  await matvec(W, X, R, C);            // warm-up (compiles pipelines)
  const t0 = performance.now();
  for (let i = 0; i < iterations; i++) await matvec(W, X, R, C);
  const ms = (performance.now() - t0) / iterations;
  if (!(ms > 0)) {
    // Headless/virtual-time browsers report 0 ms; skip the throughput claim
    // rather than invent one.
    report.matvec = { rows: R, cols: C, ms: null, gbs: null, note: 'clock did not advance' };
    log('matvec ' + R + 'x' + C + ': clock did not advance, throughput not measured',
        'muted');
  } else {
    const gbs = (W.byteLength + X.byteLength) / (ms / 1000) / 1e9;
    report.matvec = { rows: R, cols: C, ms: +ms.toFixed(3), gbs: +gbs.toFixed(1) };
    log(`matvec ${R}x${C}: ${ms.toFixed(1)} ms/token-layer → ${gbs.toFixed(1)} GB/s`,
        gbs > 20 ? 'ok' : 'bad');
  }

  // ---- what that implies for Qwen3 layers --------------------------------
  const layerMb = { qwen3_0_6b_int8: 15.7, qwen3_1_7b_int8: 50, qwen3_8b_int8: 250 };
  report.roles = {
    role_client: true,
    role_worker: false,
    worker_blocker: 'the WGSL block kernels are not implemented yet (docs/WEBGPU.md)',
  };
  log('role: CLIENT — this device can chat through the coordinator today', 'ok');
  log('role: WORKER — not yet: the browser worker kernels are not built',
      'bad');
  report.layersThatFit = {};
  for (const [name, mb] of Object.entries(layerMb)) {
    report.layersThatFit[name] = Math.floor(maxOk / mb);
  }
  log('layers of Qwen3-0.6B int8 (15.7 MB each) that fit: ' +
      report.layersThatFit.qwen3_0_6b_int8);

  finish();
}

async function post(payload) {
  try {
    await fetch('/probe/report', { method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
  } catch (e) { /* offline is fine */ }
}

async function finish() {
  try {
    await fetch('/probe/report', { method: 'POST', headers: {'Content-Type': 'application/json'},
                                   body: JSON.stringify(report) });
  } catch (e) { /* offline is fine */ }
  log('report sent to the coordinator', 'muted');
}
main().catch(e => { log('probe failed: ' + e, 'bad'); report.error = String(e); finish(); });
</script>
</main></body></html>
"""
