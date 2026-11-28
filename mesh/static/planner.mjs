// The planner in the page (Decision #184, step 2): which devices carry which layers.
// A line-for-line port of mesh/planner.py (same loops, same order, same tie rules), so a
// page host plans exactly like the Python host; tests/test_planner_js.py compares the two
// on thousands of random pools. "host" here = the hosting device itself (the Python
// host's "Mac"): it always runs the last layers, next to the output layer.
//
// Device: { name, ms_per_layer, max_layers, round_trip_ms }

export const MIN_SHARE = 0.05;     // Decision #180: a real share of the model...
export const SPEED_FACTOR = 8;     // ...and no slower than 8x the fastest device

export class PlanError extends Error {}

export function minLayers(total, minShare = MIN_SHARE) {
  return Math.max(1, -Math.floor(-Math.floor(total * minShare * 1000) / 1000));
}

export function carriesLayers(devices, total, { minShare = MIN_SHARE, speedFactor = SPEED_FACTOR } = {}) {
  const need = minLayers(total, minShare);
  const big = devices.filter((d) => Math.min(d.max_layers, total) >= need);
  const fastest = big.length ? Math.min(...big.map((d) => d.ms_per_layer)) : null;
  const out = {};
  for (const d of devices) {
    if (Math.min(d.max_layers, total) < need) out[d.name] = `holds ${Math.max(0, d.max_layers)} layer(s), under the ${need}-layer minimum`;
    else if (fastest && d.ms_per_layer > speedFactor * fastest) out[d.name] = `${d.ms_per_layer.toFixed(1)} ms per layer, over ${speedFactor}x the fastest device`;
    else out[d.name] = '';
  }
  return out;
}

export function planLatency(devices, total, hostMs, hostMax, hostMin = 1, minSlice = 1) {
  if (total <= 0) throw new PlanError('model has no layers');
  const caps = devices.map((d) => Math.max(0, Math.min(d.max_layers, total)));
  const reachable = caps.reduce((a, b) => a + b, 0) + hostMax;
  if (reachable < total) throw new PlanError(`not enough memory in the cluster: the model has ${total} layers, the devices can hold ${reachable}`);
  let best = [[0, []]];
  for (let i = 1; i <= total; i++) best.push([Infinity, []]);
  devices.forEach((device, di) => {
    const cap = caps[di];
    const nxt = Array.from({ length: total + 1 }, () => [Infinity, []]);
    best.forEach(([cost, picks], used) => {
      if (cost === Infinity) return;
      for (let k = 0; k <= Math.min(cap, total - used); k++) {
        if (k > 0 && k < minSlice) continue;
        const extra = k === 0 ? 0 : device.round_trip_ms + k * device.ms_per_layer;
        if (cost + extra < nxt[used + k][0]) nxt[used + k] = [cost + extra, picks.concat([k])];
      }
    });
    best = nxt;
  });
  let winner = null;
  best.forEach(([cost, picks], used) => {
    const host = total - used;
    if (cost === Infinity || !(hostMin <= host && host <= hostMax)) return;
    const t = cost + host * hostMs;
    if (winner === null || t < winner[0]) winner = [t, picks, host];
  });
  if (winner === null) throw new PlanError('no placement satisfies the memory limits');
  const [t, picks, host] = winner;
  const layers = {};
  devices.forEach((d, i) => { layers[d.name] = picks[i]; });
  return { layers, host_layers: host, ms_per_token: Math.round(t * 10) / 10 };
}

export function rangesFromPlan(plan, order) {
  const names = [], ranges = [];
  let start = 0;
  for (const name of order) {
    const n = plan.layers[name] || 0;
    if (n > 0) { names.push(name); ranges.push([start, start + n]); start += n; }
  }
  return { names, ranges, hostStart: start };
}

// 11-28 (Butch: "my Mac has to keep re-downloading layers every time we reload"): the plan says how
// MANY layers each device carries; which ones is free. Pick the order of devices that reuses the
// most layers they already hold (saved on the device, or loaded right now), so a reload or a new
// device joining doesn't reshuffle everyone. have: name -> Set of layer numbers.
export function stickyOrder(plan, order, have) {
  const carry = order.filter((n) => (plan.layers[n] || 0) > 0);
  const rest = order.filter((n) => !((plan.layers[n] || 0) > 0));
  const score = (seq) => {
    let s = 0, at = 0;
    for (const n of seq) { const k = plan.layers[n], h = have.get(n); if (h) for (let L = at; L < at + k; L++) if (h.has(L)) s++; at += k; }
    return s;
  };
  if (carry.length > 7) return order;               // 5,040 orders at most; past that keep it as is
  let best = carry, bestScore = score(carry);
  const permute = (left, seq) => {
    if (!left.length) { const sc = score(seq); if (sc > bestScore) { best = seq.slice(); bestScore = sc; } return; }
    for (let i = 0; i < left.length; i++) permute(left.slice(0, i).concat(left.slice(i + 1)), seq.concat([left[i]]));
  };
  permute(carry, []);
  return best.concat(rest);
}

// tuples (number, ...picks) compared like Python
function lt(a, b) {
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    if (i >= a.length) return true;
    if (i >= b.length) return false;
    if (a[i] < b[i]) return true;
    if (a[i] > b[i]) return false;
  }
  return false;
}

export function planThroughput(devices, total, hostMs, hostMax, hostMin = 1, headMs = 60, minSlice = 1) {
  if (total <= 0 || hostMin < 1 || hostMax < hostMin) throw new PlanError('invalid model size or host layer limits');
  if (![hostMs, headMs].every((x) => Number.isFinite(x) && x >= 0)) throw new PlanError('invalid host timings');
  const names = devices.map((d) => d.name);
  if (new Set(names).size !== names.length) throw new PlanError('duplicate device names');
  for (const d of devices) {
    if (d.max_layers < 0 || ![d.ms_per_layer, d.round_trip_ms].every((x) => Number.isFinite(x) && x >= 0)) throw new PlanError('invalid device capacity/timing');
  }
  const caps = devices.map((d) => Math.min(d.max_layers, total));
  if (caps.reduce((a, b) => a + b, 0) + hostMax < total) throw new PlanError('not enough memory in the cluster');
  const thresholds = new Set();
  for (let h = hostMin; h <= Math.min(hostMax, total); h++) thresholds.add(h * hostMs + headMs);
  devices.forEach((d, i) => { for (let k = 1; k <= caps[i]; k++) thresholds.add(d.round_trip_ms + k * d.ms_per_layer); });
  const solve = (bound) => {
    let best = new Map([[0, [0, []]]]);
    devices.forEach((d, di) => {
      const nxt = new Map();
      for (const [used, [latency, picks]] of best) {
        for (let k = 0; k <= Math.min(caps[di], total - used); k++) {
          if (k > 0 && k < minSlice) continue;
          const stage = k ? d.round_trip_ms + k * d.ms_per_layer : 0;
          if (stage > bound + 1e-10) continue;
          const key = used + k, cand = [latency + stage, picks.concat([k])];
          const cur = nxt.get(key);
          if (!cur || lt([cand[0], ...cand[1]], [cur[0], ...cur[1]])) nxt.set(key, cand);
        }
      }
      best = nxt;
    });
    let winner = null;
    for (const [used, [latency, picks]] of best) {
      const host = total - used;
      if (!(hostMin <= host && host <= hostMax)) continue;
      const hostStage = host * hostMs + headMs;
      if (hostStage > bound + 1e-10) continue;
      const cand = [latency + hostStage, picks, host];
      if (winner === null || lt([cand[0], ...cand[1], cand[2]], [winner[0], ...winner[1], winner[2]])) winner = cand;
    }
    return winner;
  };
  const sorted = [...thresholds].sort((a, b) => a - b);
  if (!sorted.length) throw new PlanError('no placement satisfies memory limits');
  let lo = 0, hi = sorted.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (solve(sorted[mid]) !== null) hi = mid; else lo = mid + 1;
  }
  const winner = solve(sorted[lo]);
  if (winner === null) throw new PlanError('no placement satisfies memory limits');
  const [t, picks, host] = winner;
  const stages = [host * hostMs + headMs, ...devices.filter((d, i) => picks[i]).map((d) => d.round_trip_ms + picks[devices.indexOf(d)] * d.ms_per_layer)];
  const layers = {};
  names.forEach((n, i) => { layers[n] = picks[i]; });
  const r3 = (x) => Math.round(x * 1000) / 1000;
  return { layers, host_layers: host, bottleneck_ms: r3(Math.max(...stages)), ms_per_token: r3(t) };
}

export const SCOUT_MAX_DEVICES = 3;
export const SCOUT_MAX_MS_PER_TOKEN = 250;

function* combinations(arr, k, start = 0, acc = []) {
  if (acc.length === k) { yield acc.slice(); return; }
  for (let i = start; i < arr.length; i++) { acc.push(arr[i]); yield* combinations(arr, k, i + 1, acc); acc.pop(); }
}

export function planScout(devices, total, crewOk = null, maxDevices = SCOUT_MAX_DEVICES, maxMs = SCOUT_MAX_MS_PER_TOKEN) {
  const pool = devices.filter((d) => d.max_layers > 0).map((d, i) => [d, i])
    .sort((a, b) => a[0].ms_per_layer - b[0].ms_per_layer || a[1] - b[1]).slice(0, 8).map(([d]) => d);
  let best = null;
  for (let k = 1; k <= Math.min(maxDevices, pool.length); k++) {
    for (const subset of combinations(pool, k)) {
      if (subset.reduce((a, d) => a + Math.min(d.max_layers, total), 0) < total) continue;
      let plan;
      try { plan = planLatency(subset, total, 0, 0, 0); } catch (e) { if (e instanceof PlanError) continue; throw e; }
      if (plan.ms_per_token > maxMs) continue;
      const { names, ranges } = rangesFromPlan(plan, subset.map((d) => d.name));
      if (crewOk && !crewOk(new Set(names))) continue;
      const cand = { names, ranges, ms_per_token: plan.ms_per_token };
      if (best === null || (names.length <= best.names.length && cand.ms_per_token < best.ms_per_token)
          || cand.ms_per_token < best.ms_per_token * 0.9) best = cand;
    }
  }
  return best;
}
