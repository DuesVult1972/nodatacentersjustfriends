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
| Swift worker as a pipeline stage (production path for the iOS app) | `evidence/verify-native.json` |
| Auth token on every frame, session ownership, frame/shape/dtype validation | `tests/test_protocol.py` |
| Separate OS processes per remote role, real sockets, real auth | `mesh/cli.py WorkerProcess` |

### Real numbers

```
single device, CPU, 28 layers        16.31 tok/s
single device, Metal/MPS, 28 layers  27.92 tok/s
3-way torch split (MPS + 2×CPU)      12.46 tok/s, prefill 203 ms
3-way with Swift/Metal stage         20.00 tok/s, prefill 325 ms
Swift/Metal worker, 8 layers/token   11.1 ms  (torch MPS does 13 layers in 5.5 ms)
```

## Implemented but NOT verified

| Item | Why |
|---|---|
| iOS app (`swift/ios/`) | never compiled: full Xcode is not installed (`xcode-select` points at Command Line Tools, no iphoneos SDK) |
| Signed `.ipa` | requires Xcode + Apple ID/team + a connected device |
| Real iPhone/iPad participation | no device was connected; layers 13–20 and 21–27 were executed by CPU processes and by the macOS GPU build, not by phones |
| TLS transport | Python worker supports `--tls-cert/--tls-key`; untested end to end, and the Swift worker does not terminate TLS |
| `.ipa` install script | `swift/build-and-install-ios.command` is written but exits early without Xcode |

## Not implemented

* Automatic discovery/pairing (mDNS, QR codes); hosts, ports, tokens and layer
  ranges are configured explicitly.
* Quantization (only fp32 weights today: ~2.4 GB total, ~62 MB per layer, which
  is more than a phone should hold); model shard download/integrity verification.
* WAN transport, NAT traversal, relaying, CUDA peers, multiple model families.
* Contribution accounting, fair scheduling, sybil resistance, public network.
* Attention and RoPE on the GPU in the Swift worker (they run on the CPU).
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
