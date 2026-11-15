# Status — 2026-11-14

Everything below was executed on this machine (Apple M3, 16 GB, macOS 26.6.2,
Python 3.13.14, torch 2.15.0, transformers 5.23.0, Swift 6.3.3 / Command Line
Tools only, no full Xcode).

## Implemented and tested on this Mac

| Item | Evidence |
|---|---|
| Real Qwen3-0.6B weights loaded from the official checkpoint (bf16 → fp32) | `tests/test_blocks.py`, `evidence/*` |
| Explicit tokenizer → embedding → 28 decoder blocks → final norm → LM head → sampling → decode | `mesh/qwen3.py`, `mesh/coordinator.py` |
| Grouped-query attention, per-head Q/K RMSNorm, rotate-half RoPE, SwiGLU, causal masking | block outputs match `transformers` within 1e-5 for the first blocks, 2.4e-4 end-to-end |
| Batched prefill (n tokens per frame) equals token-by-token decoding | `test_batched_prefill_equals_token_by_token` |
| Per-session KV cache, session isolation, position continuity enforced | `test_kv_cache_is_per_session`, `test_sessions_are_isolated`, `test_position_checks` |
| Three-stage layer pipeline over authenticated TCP with binary float32 frames | `mesh/cli.py demo`, `evidence/demo-3stage.json` |
| Coordinator is also a worker (Mac executes layers 0–12 in-process) | `plan[0].transport == "in-process"` |
| Per-device instrumentation (`layers`, `layer_tokens`, `tokens_processed`, `ms`, device) | `evidence/demo-*.json` |
| Worker loss → standby replica promoted → KV rebuilt from prefix → identical output | `evidence/failover.json`, `test_worker_loss_fails_over_to_replica` |
| Worker loss without replica fails loudly (no silent wrong output) | `test_lost_worker_without_replica_raises` |
| Native Swift worker executing real Qwen3 blocks on the Apple GPU via custom Metal kernels | `swift/build-macos.sh`, `tests/test_native.py` |
| GPU attention, per-head Q/K RMSNorm, RoPE and KV append in Metal — one sync per token | `swift/Sources/MetalEngine.swift`, `scripts/time_swift.py` |
| Chunked prefill (bounded memory, testable mid-prefill failure) | `generate_ids(prefill_chunk=…)`, `test_worker_loss_during_chunked_prefill_recovers` |
| Shadow verification against a replica, peer quarantine, KV rebuild | `evidence/cheat.json`, `test_lying_worker_is_quarantined` |
| Double failure aborts instead of returning corrupt text | `test_double_failure_aborts_instead_of_corrupting` |
| int8 weight-only quantization with per-row scales | `--native-quantize int8`, `scripts/quant_error.py` |
| Browser worker over WebSocket (phone dials out, answers frames) | `mesh/wsproto.py`, `mesh/host.py`, `evidence/wire-parity.json` |
| Multi-worker pipeline: two phones + Mac, all 28 layers, cosine 1.000000 | `mesh host --workers 2 --check` |
| **Known bug:** browser prefill (n>1 rows) diverges — 2 rows gives cosine 0.977 vs 1.000000 for 1 row | `mesh host --rows 2`, `scripts/debug_host_pipeline.py` |
| Browser capability probe (`/probe`): WebGPU availability, max buffer, matvec parity | `mesh/probe.py`, `docs/WEBGPU.md`, `evidence/webgpu-probe.json` |
| Two-machine install runbook with exact commands and known failure modes | `docs/INSTALL.md` |
| Capacity planner (`mesh plan`) from config.json: memory fit + projected tok/s, calibrated to measured per-layer costs | `mesh/capacity.py`, `tests/test_capacity.py`, `docs/CAPACITY.md` |
| Second checkpoint validated end to end (Qwen3-1.7B, mixed bf16/fp32 stages) | `evidence/demo-1.7b.json` |
| `nodes.json` cluster file: weight-based layer assignment, memory budget, gap/token validation | `tests/test_cluster.py`, `docs/MVP.md` |
| `mesh doctor`: reachability, model/layer verification, RTT and per-stage forward timing | `mesh/cli.py doctor`, `scripts/cluster_smoke.py` |
| `mesh chat --nodes`: serve a prompt through a configured cluster | `scripts/cluster_smoke.py` |
| TLS client (`--tls-ca` / `--tls-insecure`) to match the worker's TLS server | `mesh/protocol.py client_tls` |
| Model identity on the wire; one worker hosts shards of several models | `test_one_worker_hosts_shards_of_two_models`, `docs/PODS.md` |
| Protocol `truncate` op (KV rollback) in Python and Swift workers | `test_truncate_rolls_back_kv_exactly`, `tests/test_native.py` |
| WAN latency injection per hop | `--latency-ms`, `test_latency_injection_does_not_change_tokens` |
| Speculative decoding with distributed KV rollback; exact, but a measured loss here | `docs/SPECULATION.md`, `evidence/latency-matrix.json` |
| Swift worker as a pipeline stage (production path for the iOS app) | `evidence/verify-native.json` |
| Auth token on every frame, session ownership, frame/shape/dtype validation | `tests/test_protocol.py` |
| Separate OS processes per remote role, real sockets, real auth | `mesh/cli.py WorkerProcess` |

### Real numbers

```
single device, CPU, 28 layers           16.31 tok/s
single device, Metal/MPS, 28 layers     27.92 tok/s
3-way torch split (MPS + 2×CPU)         12.5–16.4 tok/s
3-way with Swift/Metal stage            17.7–19.8 tok/s
3-way with Swift/Metal int8 stage       26.7 tok/s
Qwen3-1.7B, 3-way, mixed bf16/fp32      7.5 tok/s
Swift/Metal worker, 8 layers, fp32       6.45 ms/token (GPU attention, 1 sync/token)
Swift/Metal worker, 8 layers, int8       3.14 ms/token
int8 vs fp32 hidden error, 8 layers      ~2.2 % relative
int8 vs fp32 greedy tokens, 48 tokens    diverges at token ~33
```

The Swift stage reports ~6.5 ms alone but ~12 ms inside the 3-way pipeline: the
torch/MPS stage and the Swift stage share this machine's single GPU. On separate
devices that contention does not exist.

## Implemented but NOT verified

| Item | Why |
|---|---|
| iOS app (`swift/ios/`) | `project.yml` generates `MeshWorker.xcodeproj` (verified with xcodegen 2.46.0) and the SwiftUI file parses, but it has never been type-checked, linked or signed: no full Xcode, no iphoneos SDK |
| Signed `.ipa` | requires Xcode + Apple ID/team + a connected device |
| Real iPhone/iPad participation | no device was connected; layers 13–20 and 21–27 were executed by CPU processes and by the macOS GPU build, not by phones |
| TLS transport | Python worker supports `--tls-cert/--tls-key`; untested end to end, and the Swift worker does not terminate TLS |
| `.ipa` install script | `swift/build-and-install-ios.command` is written but exits early without Xcode |

## Not implemented

* Automatic discovery/pairing (mDNS, QR codes); hosts, ports, tokens and layer
  ranges are configured explicitly.
* Placement planner, shard distribution/swarms, per-model routing and eviction —
  the control plane for serving many models (see `docs/PODS.md`).
* Quantization beyond weight-only int8: no calibration/outlier handling (hence the
  ~33-token divergence), no activation quantization, no int4. Full fp32 is still
  the default: ~2.4 GB total, ~62 MB per layer, more than a phone should hold.
* Model shard download and integrity verification.
* WAN transport, NAT traversal, relaying, CUDA peers, multiple model families.
* Contribution accounting, fair scheduling, sybil resistance, public network.
* Thermal/power governors and battery-aware scheduling on the workers.
* Independent replica assignment (both replicas on peers chosen by the
  coordinator, currently a standby attached to the same primary).
* A Mac GUI; the current interface is the CLI.
* Dynamic re-partitioning after a loss: failover uses a replica with the same
  layer range because a worker cannot load a different range at runtime.

## Honest acceptance status (from the master handoff)

- [x] Pretrained Qwen generates coherent text through a distributed layer pipeline
- [x] Per-device trace proves all three stages executed their layers for that request
- [x] Token-level parity with a single-device reference, multiple sessions isolated
- [x] Worker disconnect and recovery verified (with replica); fails safely without
- [ ] Native Mac app installs and launches (CLI binary only)
- [ ] iPhone and iPad apps compile, sign, install, launch (no Xcode here)
- [ ] All three physical devices discover/authenticate without manual IP setup
- [ ] Nontechnical installation path

## Immediate next actions for a machine with Xcode + devices

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
brew install xcodegen
cd swift && ./build-and-install-ios.command     # builds MeshWorker.app for the device
```

Then, on each mobile device, copy `Qwen3-0.6B/` into the app's Documents folder
(Finder → device → Files → Mesh Worker), open the app, and enter the worker token
and the layer range that the coordinator planned for that device. Add the device
entry (LAN IP, port 9200, token, range) to the coordinator's node list. Expected
first failures: Metal memory pressure with fp32 weights on a phone, and thermal
throttling under sustained decode; both need the quantization work above.
