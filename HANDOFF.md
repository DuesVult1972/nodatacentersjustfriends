# Nodatacentersjustfriends — complete handoff

**Date:** 2026-11-15 · **Repo:** `~/Nodatacentersjustfriends` · **Tests:** 67 passing · see `git log` for HEAD

Read this file first. It is written so that someone with no context — a new
engineer, or another agent such as Claude Code — can pick the work up cold, know
what is real, what is broken, and what to do next.

**Status legend.** Every factual claim below carries one tag, and nothing is stated
without one:

| tag | meaning |
|---|---|
| `[M]` | **measured** on this machine; the evidence file is named |
| `[P]` | **projection** from measured constants — not observed end to end |
| `[U]` | **unverified**: code exists but was never executed in that environment |
| `[X]` | **broken or not implemented**; do not present it as working |

---

## 1. The thesis

Computing is getting personal-scale clusters without the cluster: a MacBook, a few
phones, a friend's gaming PC. They sit idle most of the day and each one is too
small to run a good model alone.

The bet: **pool them into one pipeline over the open internet, so a group of
ordinary devices can run a model none of them could run alone, at a speed that still
feels local.**

Concretely, the target is not "one model spread over thousands of strangers" — that
scales badly, because every extra stage adds a network round trip to every token.
The two directions are not symmetric:

* **Depth does not scale.** Each added stage adds ~1 RTT per token. At 4 stages with
  25 ms hops, the floor is 100 ms/token before any compute. Past ~8 stages it is
  worse than running a smaller model locally.
* **Breadth does scale.** Adding a peer does not lengthen anyone's request; it adds
  room for another model replica. Thousands of peers should host *hundreds* of
  models, each sharded across a small local "pod" of ~20 co-located machines.

So the long-term shape is a network of **pods**, and the near-term shape is **one
pod made of your own devices**: this MacBook, an iPad, two iPhones. That is what this
repository builds. State of it today: `[M]` Qwen3-0.6B generates correct text across
this Mac and two browser tabs at ~22 tok/s; `[X]` the pipeline does not yet survive a
browser reply larger than ~64 KB, which blocks both the second prompt and the 1.7B
model (§4).

Why the browser on iOS (and not a native app):

* a native iOS worker needs full Xcode, a paid Apple developer account for a
  stable install, per-device signing and 7-day expiry on a free account;
* a Safari tab with **WebGPU** computes on the device GPU with no signing, no App
  Store, no cable, and — because the tab dials *out* over a WebSocket — no NAT
  traversal problem either;
* the same page runs on iPhone, iPad, Mac, Windows and Android: one artefact.

The cost is that a browser tab must stay in the foreground and is memory-limited.
Those are platform rules, not bugs (§8).

Reference points the owner cares about: WiCI-style "wireless compute" hardware is
the inspiration; the achievable version of that idea in software is a pipeline of
devices with one residual-stream frame per hop.

---

## 2. What is actually done (and what the numbers say)

Everything below was measured on this machine; the evidence files are in
`evidence/` and can be regenerated (§6).

### 2.1 Qwen3-0.6B, three processes, TCP pipeline

| item | result |
|---|---|
| `[M]` token-for-token parity vs `transformers` | hidden diff 2.4e-4, logits ~4e-5 |
| `[M]` throughput, single CPU | 16.3 tok/s |
| `[M]` throughput, single MPS | 27.9 tok/s |
| `[M]` throughput, 3-stage pipeline (MPS + 2× CPU) | 12.5–16.4 tok/s |
| `[M]` 3-stage with the native Swift/Metal worker as one stage | 17.7–19.8 tok/s |
| `[M]` int8 stage (Swift) | 26.7 tok/s, ~2 % hidden error, greedy divergence after ~33 tokens |
| `[M]` failover: worker killed, standby promoted | works; KV rebuilt by replaying the prefix |
| `[M]` failover: two workers killed | aborts loudly, never returns wrong text |
| `[M]` lying peer (`--corrupt`) | quarantined by shadow verification (relative 0.048 > 0.02), text still correct |

### 2.2 Browser GPU worker (the phone route)

WGSL kernels for a Qwen3 block: int8 matvec, RMSNorm, per-head QK-norm + RoPE
(HF `rotate_half`), KV write, grouped-query attention, SwiGLU, residual add. One
command encoder per token; per-layer KV buffers.

| item | result |
|---|---|
| `[M]` 28 layers of 0.6B, int8, on one Apple GPU in a browser tab | max abs 3.8e-4, rel L2 4.2e-6, **cosine 1.000000** vs torch on the same int8 weights |
| `[M]` same, vs float32 torch | rel L2 6.6 % (the cost of int8, as expected) |
| `[M]` speed, whole 0.6B on one GPU, in-tab | 25.5 ms/token ≈ 39 tok/s (faster than torch/MPS: far fewer dispatches) |
| `[M]` two browser workers + Mac, all 28 layers in one pipeline | **cosine 1.000000**, 12.5 + 12.0 + 47.4 ms per stage |
| `[M]` text generation through the two phones + Mac (one run, not a benchmark) | `"Two primary colours are **red** and **blue**."` at **22.2 tok/s** |
| `[M]` 1.7B shards built; `[U]` full generation (blocked by §4) | shards built (202 MB/stage), both phones load and compute 17 prefill rows in ~150 ms — then blocked by §4 |

### 2.3 Capacity planning `[P]` (calibrated projection)

Per-layer cost was measured on 0.6B and 1.7B and fitted; the model reproduces both
measured points within 4 %.

| model | dtype | Mac + 2 gaming PCs | projected `[P]` |
|---|---|---|---|
| Qwen3-8B | bf16 | 13.9 GB | ~12 tok/s |
| Qwen3-14B | bf16 | 26.4 GB | ~9.8 tok/s |
| Qwen3-32B | int4 | 15.6 GB | ~10.3 tok/s |
| Qwen3-30B-A3B (MoE) | int4 | 15.9 GB | ~13.4 tok/s |
| Qwen3-235B-A22B | int4 | 124 GB — needs ~8 peers | — |

Status of that table: the layer-cost constants are `[M]` (0.6B and 1.7B, §2.2 and
`evidence/layer-profile.json`); the projections themselves are `[P]`. The `cuda` row
is `[U]` — 700 GB/s is an assumption, no NVIDIA GPU was available. The int4 column is
`[X]` for this runtime: int4 kernels do not exist here (only the Swift worker has
int8). Decode only — prefill and KV growth are excluded.

### 2.5 Claims register — one row per claim in this document

| # | claim | tag | evidence / reason |
|---|---|---|---|
| 1 | 0.6B matches `transformers` token for token | `[M]` | `evidence/verify-3stage.json` |
| 2 | 3-stage TCP pipeline runs and streams | `[M]` | `evidence/demo-3stage.json` |
| 3 | Failover promotes a standby and rebuilds KV | `[M]` | `evidence/failover.json` |
| 4 | Double failure aborts instead of answering wrongly | `[M]` | `tests/test_distributed.py` |
| 5 | A lying worker is quarantined | `[M]` | `evidence/cheat.json` |
| 6 | WGSL kernels match torch on int8 weights | `[M]` | `evidence/gpu-parity.json` (cos 1.000000) |
| 7 | Two browser workers + Mac = one 28-layer pipeline | `[M]` | `evidence/wire-parity.json` |
| 8 | Text generated through two browsers + Mac | `[M]` | `evidence/host-generate.json` (one run) |
| 9 | Speculation is a loss with a same-family draft | `[M]` | `evidence/latency-matrix.json` |
| 10 | Capacity projections for 8B–235B | `[P]` | `evidence/capacity.json`, constants `[M]` |
| 11 | CUDA bandwidth 700 GB/s | `[U]` | no NVIDIA GPU available |
| 12 | int4 weights at the projected speed | `[X]` | no int4 kernels in this runtime |
| 13 | 1.7B end-to-end generation | `[X]` | blocked by §4; shards build `[M]` |
| 14 | Second prompt on a live connection | `[X]` | §4 |
| 15 | Fresh venv + model download in `install.py` | `[U]` | only the `--skip-deps` path was run |
| 16 | Windows installer (`Windows-Install.bat`) | `[U]` | never executed on Windows |
| 17 | iOS app | `[X]` | never compiled; no Xcode on this machine |
| 18 | Chain mode (worker→worker forwarding) | `[X]` | not implemented |
| 19 | Pods / placement planner / routing | `[X]` | design only (`docs/PODS.md`) |
| 20 | Shard checksums to prove which weights a peer serves | `[X]` | not implemented |

### 2.4 A recorded negative result `[M]`

Speculative decoding was implemented (local early-exit draft, k+1-row verification,
KV rollback) and **measured as a loss** with a same-checkpoint draft: 0.32× at 0 ms
RTT, 0.65× at 50 ms, 1.02× at 150 ms, because a 24/28-layer draft is 86 % of the
target's compute and agrees only 16 % of the time. The formula and the regime where
it does win are in `docs/SPECULATION.md`. Do not rebuild this expecting a win with a
large draft.

---

## 3. Architecture

### 3.1 Two transports, one protocol

The wire format is `uint32 BE json_len | json | uint32 BE blob_len | blob`
(float32 little-endian activations). One frame per hop, one reply per request.

* **TCP** — used by the coordinator to drive Python/Swift workers that can listen.
* **WebSocket** — used by browser workers, which cannot accept inbound connections
  and therefore *dial out* to the host. One WebSocket binary message == one frame.

`mesh/wsproto.py` is a dependency-free RFC 6455 server plus a socket-shaped adapter,
so `protocol.Connection` works unchanged over either transport.

### 3.2 Roles

```
                    ┌────────────── coordinator (this Mac) ─────────────┐
 chat UI  ──HTTP──▶ │ embed → [stage 0] → [stage 1] → … → [stage n] → head │
                    └───────┬──────────────────┬──────────────────┬──────┘
                            │ TCP              │ WebSocket (wss)  │ in-process
                       Python/Swift worker   browser tab        local BlockRunner
```

Stages are ordered; each owns its KV cache; the coordinator owns the session and
never asks a worker to hold conversation state.

### 3.3 Key modules

| file | role |
|---|---|
| `mesh/qwen3.py` | the single source of block maths: RMSNorm, RoPE (HF layout), GQA attention, SwiGLU, batched prefill, per-session KV, `truncate()` for rollback |
| `mesh/protocol.py` | frame codec, `Connection` (send + await reply), hello, error codes |
| `mesh/worker.py` | TCP worker: `hello/reset/truncate/stats/forward`, multi-model registry (`--share id=path:a:b`) |
| `mesh/coordinator.py` | `Stage`, `Pipeline`, `Coordinator`: sampling, prefill chunking, failover, shadow verification, speculation, `DraftModel` |
| `mesh/webbk.py` | WGSL kernels + browser engine + browser worker loop (hello/forward/reset/truncate/stats) |
| `mesh/wsproto.py` | minimal WebSocket server and socket adapter |
| `mesh/host.py` | the phone host: serves `/worker`, `/shader.js`, `/shard`, `/chat`, `/status`, `/diag`, upgrades `/ws`; `WSStage`, `LocalStage`, `HostPipeline` |
| `mesh/shard.py` | int8 per-row quantisation of a layer range into manifest + blob, cached by **range** |
| `mesh/gpucheck.py` | parity harness: torch on the same int8 weights (kernel bugs) and on fp32 (quantisation cost) |
| `mesh/capacity.py` | `mesh plan`: memory fit + projected tok/s from a `config.json` |
| `mesh/cluster.py` | `nodes.json`: weight-based layer assignment, memory budgets, validation |
| `mesh/link.py` | LAN address discovery, `.webloc` for AirDrop, TLS detection |
| `mesh/tlscert.py` | self-signed certificate with SANs (needed for WebGPU's secure context) |
| `mesh/webui.py` | chat UI + `/probe` capability page |
| `mesh/probe.py` | WebGPU probe page (adapter, max buffer, matvec parity) |
| `mesh/cli.py` | `demo|verify|failover|cheat|host|web|link|plan|doctor|chat` |
| `swift/Sources/*` | native macOS/iOS worker: Metal kernels, KV, worker server, arg parsing |
| `swift/ios/*` | SwiftUI app + XcodeGen project (never compiled here — no Xcode) |
| `install/*` | one-click installers (macOS `.command`, Windows `.bat`) and `install.py` |

---

## 4. The one blocking bug (start here)

**Symptom.** With two browser workers plus the Mac, the first prompt answers
correctly. The second returns an empty body. At 1.7B the *first* prompt fails too.

**Evidence chain** (reproduced many times, `docs/MILESTONE-2.md` has the logs):

1. The host sends `stats` and `reset`; both phones answer (`reader_frame` ids 1–2).
2. The host sends `forward #3` with a 16–17 row activation.
3. The page logs `<- forward #3`, computes it (`done in 46–154 ms`) and calls
   `ws.send`.
4. The page reports `buffered=0->131138, state=1` — the bytes are queued and
   **never drain**.
5. The host never logs a `reader_frame` with id 3, and times out.

**Size correlation.** 0.6B prefill reply is 65 KB → arrives. 1.7B prefill reply is
131 KB → lost. Small frames (stats/reset) always arrive.

**What is ruled out.** `scripts/ws_large_frame.py` round-trips frames of 16 B … 1 MB
over a plain socket through the same `mesh/wsproto.py` code: all fine. So the framing
is correct; the fault is specific to the connection that `ThreadingHTTPServer`
wrapped.

**Attempted and reverted** (both made things worse; the 0.6B path was restored and
verified):
* close/recreate `rfile` unbuffered → all reads broke;
* read through `rfile.read1` → reply still lost.

**The structural fix to implement.** Stop upgrading inside `BaseHTTPRequestHandler`.
Accept on a raw socket, peek the first line, and route `/ws` connections directly to
the WebSocket loop — no `rfile`, no buffered reader, no mixing of streams. Keep the
HTTP routes on the existing server (or a small hand-rolled responder).

**Experiments, in order, after that fix:**
1. Re-run `mesh host --workers 2 --chat` with the two headless workers (§6.4). Three
   consecutive prompts must all answer.
2. Repeat with `--model models/Qwen3-1.7B` (needs only 8 phone layers, 202 MB/stage).
3. Then try 4 phone layers × 2 on 1.7B and note per-stage ms.

---

## 5. Repository map

```
mesh/           Python: protocol, workers, coordinator, browser engine, host, tools
swift/          native worker (Metal), iOS app sources + XcodeGen project
install/        one-click installers; install.py is the single implementation
tests/          67 tests: protocol, blocks, distributed, native, cluster, capacity,
                shard, host, link, tls
scripts/        benchmarks, probes, diagnostics (see §6)
docs/           AUDIT, PROTOCOL, STATUS, SPECULATION, PODS, CAPACITY, INSTALL,
                INSTALLERS, WEBGPU, MILESTONE-2, MVP, IOS-BUILD
evidence/       JSON results referenced throughout this document
configs/        config.json for the Qwen3 ladder (planning needs no weights)
models/         downloaded checkpoints (gitignored)
shards/         int8 shard cache (gitignored, regenerable)
```

---

## 6. How to run it

### 6.1 Install (human-friendly)

```bash
install/Mac-Install.command       # venv, deps, model, native worker, nodes.json
install/Mac-Start.command         # chat at http://127.0.0.1:8765 (local only)
install/Mac-Start-Cluster.command # chat over nodes.json, doctor-gated
```

`[M]` these three were executed on this Mac, but `install.py` was run with
`--skip-deps` against an existing `.venv` and an already-downloaded model: the
**fresh** venv + download path is `[U]`. `install/Windows-Install.bat` and the
`Start-Worker.bat` it generates are `[U]` — they have never been executed on Windows.
The iOS app is `[X]` — never compiled (no Xcode here).

Stable URLs (token pinned) are produced by:

```bash
python -m mesh.cli host --model models/Qwen3-0.6B --workers 2 --phone-layers 8 \
       --port 8770 --tls --chat --token nodatacentersjustfriends
python -m mesh.cli link --worker --airdrop    # writes ~/Desktop/Nodatacentersjustfriends Worker.webloc
```

`--tls` is **not optional for WebGPU**: browsers expose `navigator.gpu` only in a
secure context, so plain `http://192.168.x.x` reports "WebGPU is not available".
Accept the self-signed certificate once per device.

### 6.2 Checks

```bash
python -m mesh.cli doctor --nodes nodes.json          # RTT, per-stage ms, model/layer checks
python -m mesh.cli plan --config configs/Qwen3-32B.json --nodes nodes.json --dtype int4
python -m mesh.cli link                              # LAN URL + .webloc for phones
```

### 6.3 Tests

```bash
PYTHONPATH=. ./.venv/bin/python -m unittest discover -s tests -t .
```

### 6.4 Headless browser harness (how the browser path is tested without a phone)

```bash
# a Chrome with WebGPU and a debugging port
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --enable-unsafe-webgpu --ignore-certificate-errors \
  --remote-debugging-port=9333 --user-data-dir=/tmp/cdpA about:blank &

# one worker tab, driving /worker and pressing Start
node scripts/worker_cdp.mjs 9333 "https://<ip>:<port>/worker?token=<token>&name=phone-a"

# a second, independent browser (do not put both tabs in one browser)
--remote-debugging-port=9334 --user-data-dir=/tmp/cdpB
```

`scripts/cdp.mjs` prints console + exceptions from any page — use it instead of
screenshots when debugging. `scripts/worker_cdp.mjs <port> <url>` connects one worker
tab and presses Start; use two *separate browsers* (9333, 9334) for two workers.

### 6.5 Regenerate evidence

```bash
PYTHONPATH=. ./.venv/bin/python scripts/latency_matrix.py   # evidence/latency-matrix.json
PYTHONPATH=. ./.venv/bin/python scripts/capacity_table.py   # evidence/capacity.json
PYTHONPATH=. ./.venv/bin/python scripts/ws_large_frame.py   # framing self-test
```

---

## 7. Numbers to quote

| claim | number | evidence |
|---|---|---|
| 0.6B parity, single device | hidden 2.4e-4 | `evidence/verify-3stage.json` |
| 3-stage TCP throughput | 12.5–16.4 tok/s | `evidence/demo-3stage.json` |
| browser block parity (28 layers) | cosine 1.000000, 3.8e-4 | `evidence/gpu-parity.json` |
| two phones + Mac, one forward | cosine 1.000000, 74 ms | `evidence/wire-parity.json` |
| two phones + Mac, generation | 22.2 tok/s | `evidence/host-generate.json` |
| speculation | 0.32×–1.02× (a loss) | `evidence/latency-matrix.json` |
| capacity | 14B bf16 ≈ 9.8 tok/s on Mac+2 PCs | `evidence/capacity.json` |

---

## 8. Hard-won gotchas (each cost time)

1. **WebGPU needs a secure context.** HTTPS with a self-signed cert, or localhost.
   Plain LAN HTTP silently has no `navigator.gpu`.
2. **iOS suspends background tabs.** A phone that is not on screen stops computing
   mid-token. Hold a screen wake lock; the prompt must come from a device that is
   *not* a worker.
3. **KV must be per layer.** One shared KV buffer let each layer overwrite the
   previous layer's keys; invisible at batch-of-one, fatal for any real prompt.
4. **Shard cache must key on the layer range.** `Path.with_suffix()` ate `.0-28` as
   a suffix, so every range mapped to one file and a device could receive the wrong
   layers. Guarded and tested now.
5. **Request ids.** Without them a late reply can be read as the answer to the next
   request.
6. **Names collide across devices.** Both phones open the same URL, so both
   registered as `device`; names are now per connection (`device`, `device-2`).
7. **Tokens starting with `-`** were parsed as options; pass `--token=value`.
8. **bf16 on CPU is ~12× slower than fp32** in torch. GPU peers bf16, CPU peers fp32.
9. **MPS has no float64.** Build RoPE tables on CPU float32, then move.
10. **safetensors header length is little-endian u64** — reading it big-endian
    produces nonsense shapes.
11. **int8 output is test-grade.** ~2 % hidden error, greedy divergence after ~33
    tokens; do not present int8 text as the model's real output.
12. **torch/MPS and the Swift worker share one GPU**; measuring them together makes
    each look slower. Measure stages separately.
13. **Disk.** The 0.6B + 1.7B models plus shards filled this machine to <1 GB free.
    Budget ~10 GB free before adding a 4B model.

---

## 9. Roadmap

**Milestone 2 — "a chat that survives"** (`docs/MILESTONE-2.md`): ten consecutive
prompts; device drop/rejoin with KV rebuilt; Mac stage on MPS (done); fast, clear
failure on a dead device; numbers recorded. Blocked by §4.

**Then:**
1. **4B across the same three devices.** Needs ~8 GB disk for weights and an int8
   shard of ~1 GB per 8-layer stage; verify it still fits the phones' memory.
2. **Reconnect + KV rebuild** for the browser stage (the coordinator already does
   this for TCP workers — reuse that path).
3. **Chain mode** (worker→worker forwarding) to halve the legs per token; the real
   RTT reduction, not the per-token-ack myth.
4. **Uniform int8 end to end** so the Mac stage is not fp32 while the phones are int8.
5. **Pods** (`docs/PODS.md`): placement planner, shard distribution, per-model
   routing — the control plane for hundreds of models.
6. **Shard checksums/manifest** so a peer can prove which weights it serves.

**Do not rebuild:** speculative decoding with a same-family draft (measured loss);
a native iOS app before the browser path is stable (signing cost, no benefit yet).

---

## 10. Resuming with Claude Code — first 90 minutes

```bash
cd ~/Nodatacentersjustfriends && git log --oneline | head -3 && ls docs
PYTHONPATH=. ./.venv/bin/python -m unittest discover -s tests -t .   # 67 pass
```

Then, in order:

1. Read `docs/MILESTONE-2.md` §"Open bug" and this file §4.
2. Implement the raw-socket `/ws` router (this file §4), keeping HTTP routes working.
3. Reproduce with two independent headless browsers (§6.4) — **not** two tabs in one
   browser, or you will chase tab-throttling phantoms.
4. Acceptance: three consecutive prompts on 0.6B answer correctly; then repeat on
   1.7B with the existing shards.
5. Only then continue the Milestone-2 list.

Definition of done for that session: `curl` three prompts in a row, all three
answered, `chat_done` logged three times, with the two headless workers still
connected — and a regression test that would have caught §4 (a frame-size matrix
through the host's real `/ws` endpoint, not just the bare socket).

---

## 11. Honest summary for whoever reads this cold

* `[M]` A real transformer pipeline works across a Mac and two browser tabs, parity
  proven against torch at cosine 1.000000, generating coherent text at ~22 tok/s
  (one run). That part is genuine and reproducible from the harness in §6.4.
* `[M]` 1.7B shards build and the phones compute a 17-row prefill in ~150 ms;
  `[X]` the pipeline cannot yet survive that 131 KB reply. One bug in the
  HTTP/WebSocket boundary of `mesh/host.py`, with a clear structural fix (§4).
* Everything else is tagged: `[M]` measured, `[P]` projection, `[U]` unverified,
  `[X]` broken/missing — see the claims register in §2.5. If a sentence in this
  document lacks a tag, treat it as an unverified design note.
* The repository is honest about its failures: speculation is recorded as a loss,
  the iOS app as never built, and the current blocker as the first thing to fix.
