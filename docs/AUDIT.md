# Audit of the nine handed-off archives

**Date:** 2026-11-14
**Method:** every archive was unpacked to `/tmp/audit`, every Python test suite was
executed, and the Swift sources were compiled with `swiftc` on this M3 MacBook.
No claim from the previous handoff was accepted without running it.

## Inventory

| Archive | Contents | Outcome |
|---|---|---|
| `MeshWorker-iPhone-iPad-source.zip` | SwiftUI app, `FullBlockEngine.swift`, MPS matvec, gateway | Swift block math is real; iOS project never built (no Xcode) |
| `local-mesh-v6-integration-fixes.zip` | same app + gateway fixes | `/chat` proxies llama.cpp, does not use workers |
| `local-mesh-build-install-v5.zip` | install scripts | scripts untested here; no signed IPA produced |
| `local-mesh-mobile-v4.zip` | earlier mobile Metal | superseded by the above |
| `mesh-fullblock-v1.zip` | 2-worker full-block TCP lab + `run_pretrained.py` | **works** with synthetic weights; pretrained path never executed |
| `distributed-qwen-mvp-iteration45.zip` | streaming loader + partition planner (8 files) | incremental, not self-contained |
| `distributed-qwen-mvp-iteration43.zip` | torch backend, backend probe, 174 files with `__pycache__` | same block math as v1, more scaffolding |
| `distributed-qwen-mvp-iteration40.zip` | TLS/auth experiments, 101 files | duplicated code, no end-to-end path |
| `local-mesh-starter.zip` | llama.cpp starter | Mac-only chat, unrelated to the mesh |

## Executed tests

```
$ python3 qwen3_runtime_lab.py          # mesh-fullblock-v1
{"passed": true, "model": "Qwen3 math, randomly initialized miniature weights",
 "worker_processes": 2, "max_activation_error": 0.0, ...}
```

```
$ python3 -m unittest test_norm_gateway test_v6_integration   # MeshWorker archive
Ran 7 tests ... OK
```
These seven tests only assert that jobs can be *queued*; they never run a
model block, and `test_v6_integration` passes `setup={'config':{},'blocks':[]}`.

```
$ python3 -m unittest test_swift_block       # MeshWorker archive
swiftc ... error: cannot find 'MetalMatrixEngine' in scope
FAILED (errors=1)
```
The Swift numerics test **does not compile on macOS**. The test compiles only
`FullBlockEngine.swift`, which unconditionally references `MetalMatrixEngine`
under `canImport(Metal)`. The earlier "Swift matches NumPy" claim therefore came
from a platform without the Metal framework (e.g. Linux), not from Apple
hardware. Adding the missing file to the compile list makes it build; the maths
itself is correct.

## Structural defects found

1. **Disconnected inference path.** `local_gateway.py` `/chat` forwards the prompt
   to `http://127.0.0.1:8081/v1/chat/completions` (llama.cpp). Worker jobs are a
   separate queue that never influences the returned text. This is exactly the
   gap described in the handoff.
2. **Gateway authentication in the URL.** The pairing token is a query string
   parameter (`/?token=...`) and plain HTTP; server logs and screenshots leak it.
3. **Per-request token checks pass the token in every frame.** Necessary for the
   old design, but the token is reused as a bearer secret over plaintext LAN.
4. **Activation transport is JSON numbers.** ~18 bytes per float and a full
   `json.loads` per token; unusable for even a 0.6B model at interactive speed.
5. **No KV-cache ownership rules.** Nothing prevented two connections from
   interleaving writes into one session's cache.
6. **Nine overlapping copies of the same block code** (`qwen3_runtime_lab.py`,
   `torch_backend.py`, `FullBlockEngine.swift`, ...), with no single canonical
   implementation and no reference-parity test against pretrained weights.
7. **`run_pretrained.py` feeds token ids one at a time from a list while
   appending, and never compares against a reference.** It cannot finish a
   generation correctly if the model emits EOS early, and its correctness was
   never demonstrated.

## What was kept

* The Qwen3 block mathematics (GQA, Q/K RMSNorm, rotate-half RoPE, SwiGLU) was
  re-implemented once in `mesh/qwen3.py` and verified against `transformers`.
* The idea of "worker holds weights + KV cache, coordinator sends one activation
  per pipeline hop" was kept, but the transport is now binary float32 frames with
  a framed, authenticated protocol.
* The Swift Metal matvec/RMSNorm kernels were replaced with a single
  runtime-compiled Metal library (`swift/Sources/MetalEngine.swift`) that also
  handles residual+norm and SwiGLU on the GPU.

## What was discarded

All nine archives remain available in
`~/Downloads/Qwen-Mesh-MASTER-HANDOFF/sources/` for reference. None of their
files are imported by this repository; there is one implementation per concern.
