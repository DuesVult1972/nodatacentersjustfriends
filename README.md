# Nodatacentersjustfriends

**New here? Read [HANDOFF.md](HANDOFF.md) first** — the thesis, what is proven with
numbers, the one blocking bug and its fix, and the 90-minute resume plan.

Peer-to-peer inference for large language models, built as a real layer pipeline:
every participating device holds a contiguous range of complete transformer
blocks and executes them for tokens produced anywhere in the mesh.

This repository runs real pretrained **Qwen3-0.6B** weights end to end. A prompt
is tokenized and embedded by the coordinator, the residual stream is pushed
through three independent processes (one on the Apple GPU via Metal, others over
authenticated TCP), and coherent text comes back — token-for-token identical to
`transformers` on the same weights.

It is not a finished product: the iPhone/iPad app has never been compiled or
signed here (no full Xcode), and no phone has ever run the worker. See
[docs/STATUS.md](docs/STATUS.md) for the implemented / tested / not-implemented
breakdown, and [docs/AUDIT.md](docs/AUDIT.md) for what was wrong with the nine
archives this replaced.

## Quick start (macOS, Apple Silicon)

```bash
python3.13 -m venv .venv
./.venv/bin/pip install torch transformers safetensors numpy
./venv-fetch-model.sh                    # ~1.5 GB Qwen3-0.6B safetensors
./swift/build-macos.sh                   # native Swift+Metal worker (CLT only, no Xcode)

make demo                                # 3-way split: Mac Metal + 2 TCP workers
make verify                              # compare against transformers
make test                                # full suite
```

Five demonstrable behaviours:

```bash
PYTHONPATH=. ./.venv/bin/python -m mesh.cli demo --native iphone        # real Metal stage
PYTHONPATH=. ./.venv/bin/python -m mesh.cli verify --native iphone      # token parity
PYTHONPATH=. ./.venv/bin/python -m mesh.cli failover --kill-after 4     # kill a peer mid-decode
PYTHONPATH=. ./.venv/bin/python -m mesh.cli cheat                       # catch a lying peer
PYTHONPATH=. ./.venv/bin/python -m mesh.cli demo --native iphone --native-quantize int8
```

## MVP over the internet (your devices + friends)

Installers: double-click `install/Mac-Install.command`, then
`install/Mac-Start.command` (browser chat at `127.0.0.1:8765`). Friends' PCs:
double-click `install/Windows-Install.bat`, then `Start-Worker.bat`.
What is one-click today and what still needs Xcode: [docs/INSTALLERS.md](docs/INSTALLERS.md).
Phones: a browser tab runs the model itself via WebGPU — no signing, no cable, dials
out so NAT does not matter. `/gpu/selftest?start=0&end=28` runs all 28 layers of
Qwen3-0.6B on the device's GPU with parity to torch (max abs 3.8e-4, cosine
1.000000) at ~25 ms/token on an M3. A tab is also a **worker** now: `python -m mesh.cli host --layers 0:4 --tls --check`
prints a URL; open it on the phone, press the button, and the device dials out over
WSS, downloads its shard and answers `forward` frames — verified at cosine 1.000000
against torch: [docs/WEBGPU.md](docs/WEBGPU.md).
Network/layer-split runbook: [docs/INSTALL.md](docs/INSTALL.md).

```bash
# on each friend's machine
python -m mesh.worker --model models/Qwen3-0.6B --layers 13:28 --device cuda \
  --name alex-pc --host 0.0.0.0 --port 9101 --token '<long-random>' --model-id qwen3-0.6b

# on yours
python -m mesh.cli plan   --config configs/Qwen3-32B.json --nodes nodes.json --dtype int4
python -m mesh.cli doctor --nodes nodes.json     # reachability, layers, RTT, per-stage ms
python -m mesh.cli chat   --nodes nodes.json --prompt "Hello"
```

`nodes.json` assigns layers by peer weight, checks each peer's memory budget and
rejects gaps, short tokens and misconfigured ranges before anything runs. Reaching
a home PC means Tailscale (recommended: encrypted, no port forwarding), a port
forward plus TLS, or nothing — there is no relay yet. Full runbook, expectations
per RTT and the operational gotchas: [docs/MVP.md](docs/MVP.md).

## Pipeline

```
prompt ──tokenizer──> ids
        │
        ├─ embedding (coordinator, in-process)
        ├─ layers  0–12  →  mac        torch + Metal/MPS, in-process worker
        ├─ layers 13–20  →  iphone     separate process, TCP, token auth
        ├─ layers 21–27  →  ipad       separate process, TCP, token auth
        │
        ├─ final RMSNorm + LM head + sampling (coordinator)
        └─ token emitted, loop back through the pipeline with the KV cache
```

Each worker owns its layer range and its per-session KV cache; only one 1024-float
residual stream crosses a hop, and no attention state ever leaves a device.

Measured on this M3 MacBook Air (16 GB), Qwen3-0.6B, greedy decoding. Single
runs; a fanless M3 Air varies ±20 % with thermal state, so ranges are given where
several runs exist.

| configuration | decode | notes |
|---|---|---|
| single device, CPU, 28 layers | 16.3 tok/s | |
| single device, Metal/MPS, 28 layers | 27.9 tok/s | |
| 3-way split, torch only (MPS + 2 CPU) | 12.5–16.4 tok/s | prefill 203–490 ms |
| 3-way split, Mac MPS + Swift/Metal + CPU | 17.7–19.8 tok/s | Swift stage 6–13 ms |
| 3-way split, Swift stage int8 | 26.7 tok/s | Swift stage 2.7 ms |
| Qwen3-1.7B, 3-way, MPS bf16 + 2 CPU fp32 | 7.5 tok/s | validates a second checkpoint size |
| Swift worker alone, 8 layers fp32 | 6.45 ms/token | GPU attention, 1 sync/token |
| Swift worker alone, 8 layers int8 | 3.14 ms/token | 2× faster, 4× smaller |

Distributed is **slower than one Metal device** for a 0.6B model: per-token
serialisation plus TCP round trips cost more than the parallelism saves. The
pipeline exists to make models larger than one device possible, not to speed up
small ones. Note that the Swift stage measures ~6.5 ms alone but ~12 ms inside
the pipeline, because both the torch/MPS stage and the Swift stage share this
one GPU; on separate devices that contention disappears.

## Verification

`mesh/cli.py verify` compares the distributed pipeline with an independent
`transformers` run of the same checkpoint.

| check | result |
|---|---|
| greedy tokens, 8 steps, 3-way torch split | identical |
| greedy tokens, 8 steps, with Swift/Metal stage | identical |
| greedy tokens, 8 steps, Swift stage int8 | identical |
| hidden-state error, 28 layers fp32 | 2.4 × 10⁻⁴ |
| Swift/Metal block range vs torch (8 layers) | ≤ 1.8 × 10⁻⁴ |
| int8 vs fp32 hidden error, 8 layers | ~2.2 % |
| int8 vs fp32 greedy tokens, 48 tokens | diverges at token ~33 |
| lying peer (`--corrupt 0.05`) | quarantined, output still correct |
| worker killed mid-decode / mid-prefill | replica promoted, KV rebuilt, identical output |
| worker killed twice | raises; never returns silently wrong text |
| speculative vs baseline greedy tokens | identical (same 24-token completion) |
| injected 15 ms RTT per hop | tokens unchanged |
| speculation at 0/25/50/150 ms RTT | 0.32×/0.54×/0.65×/1.02× of baseline (negative result) |

Evidence: `evidence/verify-*.json`, `evidence/demo-*.json`,
`evidence/failover.json`, `evidence/cheat.json`, `evidence/bench-single.json`.

## Trust: shadow verification

Replicas are no longer just spares. With `--verify-every 1` the coordinator
executes every token on the primary **and** its replica and compares the
activations (relative tolerance 2 %). A peer that disagrees is quarantined, the
replica is promoted, the KV cache is rebuilt from the token prefix, and the
session continues.

```
$ mesh.cli cheat      # one worker returns activations scaled by 1.05
"recovered": ["quarantined iphone->iphone-replica"],
"verification": {"iphone-replica": {"verified_tokens": 6, "verify_max_rel_diff": 0.0476,
                                    "mismatches": 1}},
"tokens_match_reference": true
```

This is the primitive that a public network needs: it converts "trust the peer"
into "compare against a second peer", at the cost of running the replica. It
catches lies and corruption, not collusion between both replicas — that needs
independent assignment, which is future work.

## Repository layout

```
mesh/
  protocol.py     framed binary protocol, auth, error mapping
  qwen3.py        Qwen3 config, safetensors reader, block math, KV cache
  worker.py       block worker (python -m mesh.worker), --corrupt for tests
  coordinator.py  sessions, planning, sampling, shadow verification, failover
  cli.py          demo / verify / failover / cheat, worker supervision
  reference.py    transformers oracle
swift/
  Sources/        protocol, safetensors, Metal kernels, Qwen3 blocks, worker server
  build-macos.sh  builds the macOS worker with Command Line Tools only
  ios/            SwiftUI app, Info.plist, XcodeGen project (generated, not built)
tests/            protocol, block, distributed and native Metal tests
install/          one-click installers (macOS .command, Windows .bat) + install.py
docs/             PROTOCOL.md, STATUS.md, AUDIT.md, IOS-BUILD.md, SPECULATION.md,
                  PODS.md, MVP.md, CAPACITY.md, INSTALL.md, INSTALLERS.md, WEBGPU.md
configs/          config.json for the model ladder (planning needs no weights)
evidence/         machine-readable results for every number above
```

## Many models, one network

A worker can host shards of several models at once
(`mesh.worker --share id=/path:start:end`, repeatable) and every protocol frame
carries a model id, so a machine is useful for more than the one model its pod was
built around. Depth does not scale (each extra stage is another RTT per token) but
breadth does: 10,000 peers ≈ 120 TB of weights ≈ ~500 pods of 20 machines, enough
for ~100 frontier models at 5 geographic replicas each. The arithmetic, cold-start
costs and the missing control plane are in [docs/PODS.md](docs/PODS.md).

## What fits, and how fast

`mesh plan` answers "my Mac plus two friends' gaming PCs — can we run 14B/32B?" from
a model's `config.json` alone, using per-layer constants fitted to measurements on
this machine (validated at two checkpoint sizes within 4 %):

| model | dtype | Mac + 2 PCs | tok/s |
|---|---|---|---|
| Qwen3-14B | bf16 | 26.4 GB, fits | 9.8 |
| Qwen3-32B | int4 | 15.6 GB, fits | 10.3 |
| Qwen3-30B-A3B (MoE) | int4 | 15.9 GB, fits | 13.4 |
| Qwen3-235B-A22B | int4 | 124 GB, needs ~8 peers | — |

More peers is not automatically faster: each extra hop costs an RTT while the extra
compute saves less. Full tables and caveats in [docs/CAPACITY.md](docs/CAPACITY.md).

## Design decisions

* **One activation per hop.** Workers see the residual stream they must
  transform, never the session, the prompt or the sampler.
* **Complete blocks, contiguous ranges.** The KV cache lives where it is computed.
* **The coordinator is also a worker.** The Mac runs layers 0–12 in-process.
* **Failover needs a replica** and rebuilds KV from the token prefix; without one
  the session aborts loudly.
* **Verification is opt-in and costs a replica**, because it doubles the compute.
* **Binary float32 frames**, JSON only for control.

## Security posture

Shared-secret authentication on every frame, constant-time comparison, session
ownership, bounded frames, strict shape and dtype validation, no arbitrary code
execution, optional TLS on the Python worker. Without TLS the token and
activations are plaintext on the LAN, and a worker can inspect the activations it
processes: prompt privacy is **not** cryptographically protected. Use chosen
peers on a trusted network. Details in [docs/PROTOCOL.md](docs/PROTOCOL.md).

## Next steps

1. Build and sign the iOS app on a machine with Xcode — [docs/IOS-BUILD.md](docs/IOS-BUILD.md)
   has the exact commands, expected failures and memory realities.
2. Independent replica assignment (so verification survives collusion), then
   redundancy sampling instead of mirroring every token.
3. int8 with calibration/outlier handling to close the ~33-token divergence gap,
   plus activation quantization.
4. Discovery and pairing (Bonjour + one-time code) and a `--nodes file.json`
   loader so a non-developer can wire three devices.
5. WAN measurement before any WAN engineering: the sequential decode cost is the
   binding constraint and should be quantified, not assumed.
