# Qwen Mesh

Peer-to-peer inference for large language models, built as a real layer pipeline:
every participating device holds a contiguous range of complete transformer
blocks and executes them for tokens produced anywhere in the mesh.

This repository is the first version that actually works end to end **on real
pretrained Qwen3-0.6B weights**: a prompt is tokenized and embedded by the
coordinator, the residual stream is pushed through three independent processes
(one on the Apple GPU via Metal, two over authenticated TCP), and coherent text
comes back. The output is token-for-token identical to `transformers` on the same
weights.

It is **not** yet a finished product. The iPhone/iPad apps have never been
compiled or signed here (this machine has no full Xcode), and no iPhone or iPad
has ever run the worker. See [docs/STATUS.md](docs/STATUS.md) for the precise
implemented/tested/not-implemented breakdown.

## Quick start (macOS, Apple Silicon)

```bash
# 1. Python environment + checkpoint (~1.5 GB download)
python3.13 -m venv .venv
./.venv/bin/pip install torch transformers safetensors numpy
./venv-fetch-model.sh          # or: huggingface-cli download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B

# 2. Distributed generation: Mac (Metal) + phone-role + tablet-role workers
PYTHONPATH=. ./.venv/bin/python -m mesh.cli demo \
    --prompt "In three sentences, explain why the sky appears blue." --max-tokens 32

# 3. Check the distributed result against transformers
PYTHONPATH=. ./.venv/bin/python -m mesh.cli verify --max-tokens 8

# 4. Native Swift + Metal worker (no Xcode needed, Metal kernels compile at runtime)
./swift/build-macos.sh
PYTHONPATH=. ./.venv/bin/python -m mesh.cli demo --native iphone --max-tokens 32

# 5. Kill a worker mid-generation and watch it recover on a replica
PYTHONPATH=. ./.venv/bin/python -m mesh.cli failover --kill-after 4 --max-tokens 16

# 6. Tests (24 tests: protocol, block numerics, distributed, native Metal)
PYTHONPATH=. ./.venv/bin/python -m unittest discover -s tests -t .
```

`demo` spawns each non-local role as a separate OS process, so the transport,
authentication, KV bookkeeping and failure handling are real — only the hardware
is shared. The role names (`mac`, `iphone`, `ipad`) describe the intended device
class; on this machine the two "mobile" roles run on the CPU.

## What the demo actually does

```
prompt ──tokenizer──> ids
        │
        ├─ embedding (coordinator, in-process)
        │
        ├─ layers  0–12  →  mac        (torch + Metal/MPS, in-process worker)
        ├─ layers 13–20  →  iphone     (separate process, TCP, auth token)
        ├─ layers 21–27  →  ipad       (separate process, TCP, auth token)
        │
        ├─ final RMSNorm + LM head + sampling (coordinator)
        └─ token emitted, loop back through the same pipeline with the KV cache
```

Each worker keeps its own per-session KV cache, so a decode step transfers one
1024-float residual stream per hop and no attention state ever leaves a device.

Measured on this M3 MacBook Air (16 GB), Qwen3-0.6B, float32, greedy decoding:

| configuration | prefill | decode |
|---|---|---|
| single device, CPU (28 layers) | — | 16.3 tok/s |
| single device, Metal/MPS (28 layers) | — | 27.9 tok/s |
| 3-way split, all torch (Mac MPS + 2 CPU) | 203 ms | 12.5 tok/s |
| 3-way split, Mac MPS + Swift/Metal + CPU | 325 ms | 20.0 tok/s |

Distributed is **slower** than one Metal device for a 0.6B model: the serial
dependency per token plus TCP round trips cost more than the parallelism saves.
That is expected and reported deliberately — the point of the pipeline is to make
models larger than one device possible, not to speed up small ones. The Swift
worker is currently the slowest stage (11 ms for 8 layers) because it synchronizes
twice per block and runs RoPE/attention on the CPU.

## Numerics

`mesh/cli.py verify` compares the distributed pipeline with an independent
`transformers` run of the same checkpoint:

| check | result |
|---|---|
| greedy tokens, 8 steps, 3-way split | identical to reference |
| greedy tokens, 8 steps, with Swift/Metal stage | identical to reference |
| max abs hidden-state error (28 layers, fp32) | 2.4 × 10⁻⁴ |
| max abs logit error | ~4 × 10⁻⁵ |
| Swift/Metal 5-layer block range vs torch | ≤ 1.8 × 10⁻⁴ |

Evidence files: `evidence/verify-3stage.json`, `evidence/verify-native.json`,
`evidence/demo-3stage.json`, `evidence/demo-native.json`,
`evidence/failover.json`, `evidence/bench-single.json`.

## Repository layout

```
mesh/
  protocol.py     framed binary protocol, authentication, error mapping
  qwen3.py        Qwen3 config, safetensors reader, block math, KV cache
  worker.py       block worker (CLI: python -m mesh.worker)
  coordinator.py  sessions, layer planning, sampling, failover + KV rebuild
  cli.py          demo / verify / failover commands, worker supervision
  failover_demo.py
  reference.py    transformers oracle used for verification
swift/
  Sources/        shared worker: protocol, safetensors, Metal kernels, Qwen3 blocks
  build-macos.sh  builds the macOS worker with Command Line Tools only
  ios/            SwiftUI app + XcodeGen project (never compiled here)
tests/            24 tests
docs/             PROTOCOL.md, STATUS.md, AUDIT.md
evidence/         machine-readable results from the runs quoted above
```

## Design decisions worth knowing

* **One activation per hop, never a remote instruction stream.** A worker owns
  its layers and KV cache; it cannot see the session, the prompt, or the sampler.
* **Complete blocks, not shards of a block.** Each worker's range is contiguous
  so the KV cache lives entirely on the device that computed it.
* **The coordinator is also a worker.** The Mac executes layers 0–12 in-process;
  there is no privileged inference server.
* **Failover needs a replica.** A standby worker holding the same layer range is
  promoted, and the coordinator replays the token prefix to rebuild KV state. With
  greedy sampling the recovered output is bit-identical to the uninterrupted run;
  without a replica the session fails loudly instead of returning wrong text.
* **Binary float32 frames.** 4 bytes per value; JSON is used only for control.

## Security posture

Shared-secret authentication on every frame, constant-time comparison, session
ownership, bounded frames, strict shape/dtype validation, no arbitrary code
execution, optional TLS on the Python worker. Without TLS the bearer token and
activations are plaintext on the LAN, and a worker can inspect the activations it
processes — prompt privacy is **not** cryptographically protected. Use only with
peers you chose, on a trusted network. Details in
[docs/PROTOCOL.md](docs/PROTOCOL.md).

## Next steps, in order

1. Build and sign the iOS app on a machine with Xcode; run the same
   `MeshWorkerService` on an iPhone and iPad over the LAN. Nothing in the Swift
   worker is macOS-specific except the `main.swift` entry point.
2. Automatic discovery and pairing (Bonjour + a QR/one-time-code flow) to replace
   hand-written host/port/token entries.
3. Quantized weights (int8/int4 with fp16 activations) so a phone can hold more
   than a few blocks; verify against the fp32 reference with the same harness.
4. Performance: batch prefill on the GPU workers, keep attention on the GPU,
   reduce per-token synchronization, measure real LAN RTT and Wi-Fi bandwidth.
5. Only then: WAN/NAT traversal, heterogeneous CUDA peers, contribution
   accounting, and the public-network concerns in the master plan.
