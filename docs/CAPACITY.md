# Capacity: which model fits, and how fast

The question this answers: *my Mac plus two friends' gaming PCs — can we run 14B,
32B, 235B, and will it be usable?*

Everything here comes from `mesh/capacity.py`, which needs only a model's
`config.json` (no weights). The cost constants are fitted to measurements on this
machine; the CUDA numbers are assumptions, clearly marked.

```bash
python -m mesh.cli plan --config configs/Qwen3-32B.json --nodes nodes.json --dtype int4
```

## Measured per-layer cost (M3 MacBook Air, 32-token context)

| model | layer size | cpu fp32 | mps fp32 | mps bf16 |
|---|---|---|---|---|
| Qwen3-0.6B | 62.9 MB | 1.506 ms | 1.895 ms | 1.460 ms |
| Qwen3-1.7B | 201.3 MB | 4.965 ms | 2.627 ms | 1.567 ms |

Fitted model: `ms_per_layer = overhead + layer_MB / bandwidth`

| device/dtype | overhead | bandwidth | check on 0.6B | check on 1.7B |
|---|---|---|---|---|
| cpu fp32 | 0.00 ms | 40 GB/s | 44.0 vs 42.2 (−4 %) | 140.9 vs 139.0 (+1 %) |
| mps fp32 | 1.56 ms | 189 GB/s | 53.0 vs 53.1 | 73.5 vs 73.6 |
| mps bf16 | 1.41 ms | 647 GB/s | 40.8 vs 40.9 | 43.8 vs 43.9 |
| cuda bf16 | 0.06 ms | 700 GB/s | **assumed** — no NVIDIA GPU available | |

Two notes that matter:

* **On MPS, per-layer overhead (1.4–1.6 ms) dominates small models.** 28 layers of
  dispatch cost ~40 ms before any bytes move. That is why a 0.6B model does not go
  faster on the GPU than on the CPU at this size, and why the Swift worker (fewer
  launches per layer) beats torch/MPS.
* **bf16 on CPU is slower than fp32** in torch on this machine — 8 layers of 1.7B
  took 512 ms in bf16 versus 43 ms in fp32. So CPU peers should run fp32, GPU peers
  bf16. Mixed-dtype clusters are supported per node.

## The ladder: Mac + two gaming PCs (RTT 25 ms, 2 hops)

Weights are split by weight 1.5 : 2.5 : 2.5 (Mac : PC1 : PC2), 12 GB usable on the
Mac and 22 GB per PC.

| model | dtype | weights | fits? | per-token | tok/s |
|---|---|---|---|---|---|
| Qwen3-4B | bf16 | 7.3 GB | yes | 23.5 ms | 13.6 |
| Qwen3-8B | bf16 | 13.9 GB | yes | 33.2 ms | 12.0 |
| Qwen3-14B | bf16 | 26.4 GB | yes | 52.0 ms | 9.8 |
| Qwen3-32B | bf16 | 62.4 GB | **no** (56 GB usable) | — | — |
| Qwen3-32B | int4 | 15.6 GB | yes | 47.2 ms | 10.3 |
| Qwen3-30B-A3B (MoE) | int4 | 15.9 GB | yes | 24.5 ms | 13.4 |
| Qwen3-235B-A22B | int4 | 124 GB | **no** — needs ~8 peers | — | — |

Same cluster, one PC instead of two:

| model | dtype | fits? | tok/s |
|---|---|---|---|
| Qwen3-14B | bf16 | no (26.4 GB vs 29.6 GB usable across 2 nodes… boundary) | — |
| Qwen3-32B | int4 | yes | 11.5 |
| Qwen3-4B | int4 | yes | 20.5 |

Notice that **more peers is not always faster**: 4B int4 goes from 20.5 tok/s on two
nodes to 15.2 on three, because the extra hop costs 25 ms while the extra compute
saves only ~8 ms. Adding machines buys capacity, not speed — the same depth-versus-
breadth result recorded in `docs/PODS.md`.

## What this means for the MVP

* **14B at ~10 tok/s** on a Mac + two gaming PCs, bf16, no quantization. That is
  readable speed and a model neither participant could run alone on a 12–22 GB box.
* **32B at ~10 tok/s** with int4. This is the sweet spot for three machines, *if*
  int4 kernels exist (today only the Swift worker has int8; see below).
* **235B-A22B is out of reach for three machines** — 124 GB of int4 weights needs
  roughly eight peers with 20 GB each, and the MoE only reads 22B per token, so the
  speed would still be respectable (≈8 tok/s projected at 8 nodes, 25 ms RTT).

## Honest caveats

* **`cuda` bandwidth is assumed at 700 GB/s, overhead 0.06 ms.** Run
  `scripts/profile_layers.py` on the actual PC and replace the row — a 3090 is
  ~936 GB/s, a 4070 ~504 GB/s, and laptop GPUs are lower still.
* **int4/int8 kernels are not implemented in the Python worker.** The table models
  them as "bf16 with 4× fewer bytes"; only the Swift/Metal worker has int8 today, and
  int8 was measured at ~2 % hidden-state error with token divergence after ~33 tokens.
* **Projections are decode only.** Prefill is roughly `prompt_tokens ×` the per-token
  compute, and KV cache growth is excluded; at 4k context on a 32B model the KV adds
  ~0.5 GB per session per stage.
* **The fit has two parameters and two measured sizes**, so it reproduces those
  sizes exactly. Agreement at 1.7B is real evidence, not proof for 32B.
* **RTT is a single number.** Real WAN jitter and queuing inflate the tail; the
  estimate uses mean RTT and will be optimistic for the slowest 5 % of tokens.
