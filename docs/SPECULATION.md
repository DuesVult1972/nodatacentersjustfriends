# Speculative decoding over a pipeline: measured, including the negative result

**Date:** 2026-11-14 · Qwen3-0.6B, 3 stages (Mac MPS + 2 CPU), greedy, 24 tokens.

## What was built

* `truncate` op in the protocol (Python and Swift workers) so a rejected draft can
  roll the KV cache back on **every** stage, keeping distributed state consistent
  with the emitted text.
* `--latency-ms` on remote stages: one-way delay per direction, i.e. it models a
  WAN hop. It is applied in `Stage._remote_forward`, so it slows the network path
  and not the local worker.
* A local draft model: the first *N* layers of the same checkpoint (early exit)
  with the shared embedding and LM head, so no extra download.
* Speculative loop: draft *k* tokens locally, verify all of them with **one**
  pipeline forward of *k+1* rows, accept the matching prefix, truncate, repeat.

Correctness: speculative output is **token-identical** to non-speculative greedy
output (`tests/test_distributed.py::test_speculation_matches_baseline_tokens`).
That test matters more than any speed number — a wrong rollout would be silent.

## The negative result

| RTT per hop | baseline tok/s | speculative tok/s (k=4, draft=24/28 layers) | acceptance | speedup |
|---|---|---|---|---|
| 0 ms | 19.91 | 6.41 | 16 % | 0.32× |
| 25 ms | 7.27 | 3.93 | 16 % | 0.54× |
| 50 ms | 5.44 | 3.51 | 16 % | 0.65× |
| 150 ms | 2.56 | 2.60 | 16 % | 1.02× |

`k=8` at 50 ms was worse still: 2.54 tok/s, 8 % acceptance.

**Speculation loses here, at every latency up to 150 ms.** The reason is visible in
the acceptance column: an early-exit draft of the *same* checkpoint is not a small
model, it is 86 % of the target's compute, and it only agrees 16 % of the time.
You pay almost a full forward pass per drafted token and amortise the round trip
over 1.6 tokens instead of 5.

That is not a bug in the mechanism; it is the mechanism's economics, and they are
unforgiving. This is exactly the kind of claim that was previously asserted and
never measured in this project, so it is recorded as a negative result.

## The economics, generally

Let `S` = hops, `R` = RTT, `c_t` = target compute per row per stage, `c_d` =
draft compute per token, `a` = acceptance, `k` = draft length:

```
base  tok/s = 1 / (S·R + S·c_t)
spec  tok/s = (1 + k·a) / (S·R + S·c_t·(k+1) + (k+1)·c_d)
```

Speculation wins when the round trip you amortise is large compared with the draft
you pay for. On this machine the draft costs ~50 ms/token, the pipeline costs
~35 ms/token and `S·R` at 50 ms is 150 ms — a ratio that favours the baseline.

## The regime where it should win (projection, not a measurement)

A 32B target on three 5090-class stages, 0.6B draft locally, `k=4`, `a≈0.6`,
`R=25 ms`, `c_t≈1.5 ms`:

```
base ≈ 1 / (75 + 4.5)          = 12.6 tok/s
spec ≈ 3.4 / (75 + 22.5 + 7.5) = 32 tok/s      (2.6×)
```

Those constants are plausible but unverified — they are the numbers a two-machine
internet test must confirm. What is verified is the machinery, the exactness, and
the formula that says when to switch it on.

## What to do with this

1. Do not enable speculation unless `1 + k·a` beats `(k+1)·c_d / (S·R + S·c_t)`.
   In deployment: measure `a` on the real draft/target pair, then compute.
2. A draft must be ≥10× cheaper than the target to pay off. Early exit at 24/28
   is not a draft, it is a copy.
3. The protocol work (`truncate`, batched verification, arbitrary row counts) is
   reusable regardless: it is also how multi-token prefill and continuous
   batching will work.

## Reproduce

```bash
PYTHONPATH=. ./.venv/bin/python scripts/latency_matrix.py     # writes evidence/latency-matrix.json
PYTHONPATH=. ./.venv/bin/python -m mesh.cli demo --draft-layers 24 --speculate-k 4 --latency-ms 50
```
