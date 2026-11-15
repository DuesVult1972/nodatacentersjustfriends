# The web-app route for iPhones and iPads

Short answer: **yes, a browser tab can be the worker** — WebGPU gives compute
shaders, WebSockets let the phone dial *out* to the coordinator, and none of that
needs Xcode, signing, an App Store review, or a cable. It also solves NAT, because
the phone opens the connection.

What a browser tab cannot do: run in the background, run while the screen is off, or
exceed the tab's memory limit. Those are the constraints to design around, not bugs.

## What was verified here

**Serve HTTPS, not HTTP.** WebGPU is only exposed in a *secure context*: on
`http://192.168.x.x` the browser reports no `navigator.gpu` at all (verified: same
URL over https gives `isSecureContext: true, gpu: true`). Use
`python -m mesh.cli web --host 0.0.0.0 --port 8765 --tls`, accept the self-signed
certificate warning once per device, then open
`http://<your-ip>:8765/probe` on any device. `python -m mesh.cli link --airdrop`
prints that address, checks it is reachable, and puts a Safari link file on your
Desktop you can AirDrop to a phone. Both devices must be on the same Wi-Fi, and the
Mac has to stay awake. The page tests WebGPU, the largest storage buffer it can allocate, and a
float32 matvec against a JavaScript reference.

On this Mac (Chrome 157, M3, headless):

| check | result |
|---|---|
| WebGPU adapter | `apple` / `metal-3` |
| max buffer / max binding | 4295 MB / 4295 MB |
| largest storage buffer allocated | 2048 MB (test stops at the first failure) |
| matvec correctness (64×64, f32) | max abs error `1.9e-7` |
| matvec throughput | not measured in headless (virtual clock); run it on the device |

The probe posts a JSON report back, so the coordinator's terminal and
`evidence/webgpu-probe.json` record what each device actually does. **Run it on the
iPhone, the iPad and your wife's iPhone** — the memory line is the number that decides
each device's share.

## It computes: full Qwen3-0.6B, all 28 layers, in a tab

`/gpu/selftest?start=0&end=28` runs the whole model on the device's GPU and the
coordinator compares the result with torch on the same int8 weights.

Measured on this Mac (Chrome 157, headless, M3 GPU, int8 shard 442 MB):

| comparison | max abs | relative L2 | cosine |
|---|---|---|---|
| vs torch on the **same int8 weights** | 3.8e-4 | 4.2e-6 | 1.000000 |
| vs torch on the original **float32** weights | 9.3 | 6.6 % | 0.99781 |

The first row means the WGSL kernels are right: float32 rounding noise only. The
second row is the cost of int8 itself, accumulated over 28 layers — the same
caveat as the Metal worker (token divergence after ~33 greedy tokens), so treat
int8 output as test-grade, not production-grade.

Timing: 37 ms for the first token, then **25.5 ms/token for all 28 layers**
(~0.9 ms/layer) — i.e. ~39 tok/s for a whole 0.6B model on one Apple GPU, inside
a browser tab, which is faster than torch on MPS (27.9 tok/s) because there are
far fewer kernel launches per layer.

## A tab is now a worker on the wire

```bash
python -m mesh.cli host --model models/Qwen3-0.6B --layers 0:4 --tls --check
# open the printed /worker?token=... URL on the device and press the button
```

The browser dials out over WSS, receives `hello`, downloads its shard, and answers
`forward`/`reset`/`truncate`/`stats` frames — the same protocol the Python and
Swift workers speak. `--check` sends one activation and compares the reply with
torch:

```
worker_hello  {"model":"Qwen3-0.6B","start":0,"end":4,"device":"webgpu","hidden":1024}
wire_parity   max_abs=7.6e-05  rel_l2=1.4e-06  cos=1.000000   forward 12.7 ms
```

Evidence: `evidence/wire-parity.json`. Transport is 150 lines of dependency-free
RFC 6455 (`mesh/wsproto.py`) plus the worker loop in `mesh/webbk.py`.

Then the whole model, split across two phones and the Mac:

```
pipeline     device 0:4 | device-2 4:8 | mac 8:28
--check      cos=1.000000   per-stage 12.5 / 12.0 / 47.4 ms
--generate   "Two primary colours are **red** and **blue**."   22.2 tok/s
```

One bug worth remembering: the KV cache was a single buffer shared by every layer,
so each layer overwrote the previous layer's keys. With one row (batch of one, first
token) that is harmless, which is why the single-activation checks passed; two rows
— i.e. every real prompt — diverged (cosine 0.977). Per-layer KV caches fixed it.

## Design for a browser worker

```
coordinator ──WebSocket──▶ phone tab (dials out; no inbound port, no NAT problem)
                │
                ├─ hello   → model id, layer range, dtype
                ├─ shard   → int8 weights + per-row scales (once, cached in OPFS)
                ├─ forward → one residual frame; WGSL matvec/attention; KV stays on GPU
                └─ reset / truncate / stats
```

* **Weights:** int8 per-row symmetric (the Swift worker already does this in
  production; the Python side needs the same quantiser to produce the shard). 0.6B
  int8 is ~600 MB total, ~21 MB/layer; 1.7B int8 ~1.7 GB, ~60 MB/layer.
* **Precision:** int8 weights × f32 activations, same as the Metal worker. Measured
  there: ~2 % hidden-state error, token divergence after ~33 greedy tokens — fine
  for a test, not for production trust.
* **KV cache:** one storage buffer per layer, `2 × kv_heads × head_dim × context × 4`
  bytes. At 512 context that is ~2 MB/layer for 0.6B — negligible next to the weights.
* **Transport:** our frame format fits in one WebSocket binary message (the 4-byte
  length prefixes are redundant but harmless), so the same `protocol.py` semantics
  apply. The coordinator needs a WebSocket listener; Python's stdlib has none, so
  either add `websockets`, or implement the ~120-line RFC 6455 handshake + frame
  reader (masked client frames only).

## The constraints that actually bite

| constraint | effect | mitigation |
|---|---|---|
| iOS suspends background tabs | phone in a pocket is not a worker | keep the tab foreground; Screen Wake Lock API (iOS 16.4+) stops the screen dimming |
| per-tab memory (much less than 4 GB on phones) | limits shard size | start with 0.6B int8 split across devices; the probe reports the real ceiling |
| thermal throttling | sustained tok/s drops | expect ~30–50 % after a few minutes; measure before promising numbers |
| WebGPU availability | iOS 26+ / Safari 26+ only | check `navigator.gpu`; older iPhones simply cannot join |
| no persistent storage guarantee | reload re-downloads weights | cache in OPFS and re-fetch from the coordinator (LAN speed) |
| tab eviction while backgrounded | session dies | coordinator rebuilds KV from the prefix, exactly like a killed worker |

## Effort to a working browser worker

| piece | size | status |
|---|---|---|
| capability probe (this doc) | done | **built, tested on macOS** |
| WebSocket framing (~120 lines, no deps) | small | not started |
| int8 shard quantiser + `/shard` endpoint in Python | small | not started (kernel exists in Swift) |
| WGSL kernels: matvec i8, rmsnorm, qk-norm+RoPE, attention, SwiGLU, residual | large | not started |
| browser worker loop + KV buffers + parity harness vs torch | medium | not started |

Rough order: a weekend for transport + shard serving + a single-layer parity test;
several more days for the full block and token-exact greedy parity. The probe exists
so that work is not started blind on a device that cannot do it.

## Why this is the right first route for phones

* No Apple developer account, no 7-day expiry, no cable, no UDID bookkeeping.
* Same page runs on iPhone, iPad, Mac, Windows, Android — one artefact.
* The phone dials out, so CGNAT and double-NAT stop mattering.
* A native iOS app is still faster (Metal, no tab limits, background allowed) — but
  it is the optimisation, not the on-ramp.
