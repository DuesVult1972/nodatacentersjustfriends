# Pods: serving hundreds of models with ten thousand peers

The pipeline scales in one direction and not the other. This note records the
arithmetic and what the code now supports.

## Depth does not scale, breadth does

Adding a peer to **one model's pipeline** adds a hop, and per-token latency grows
linearly with hop count: 4 stages at 25 ms RTT is 100 ms/token before compute.
Depth has a ceiling around 4–8 stages. That is the diminishing return you noticed.

Adding a peer to the **network** adds room for another model replica. That is
partitioning, not pipelining: it does not lengthen anybody's request. This is the
axis that scales to hundreds of models.

**Design rule:** never grow a model's stage count to use more peers; grow the
number of replicas instead.

## Sizing, with round numbers

Assume 12 GB of usable weights memory per peer (a 16 GB Mac after the OS, a 24 GB
GPU after framework overhead). 10,000 peers ≈ **120 TB** of aggregate weights.

int4 footprints, including scales and overhead:

| model | weights (int4) | peers per replica @12 GB |
|---|---|---|
| 32B dense | ~17 GB | 2 |
| 70B dense | ~37 GB | 4 |
| 123B dense | ~65 GB | 6 |
| 235B-A22B | ~125 GB | 11 |
| 405B dense | ~215 GB | 18 |
| 671B-A37B | ~355 GB | 30 |

A **pod** is a co-located set of peers with ≤25 ms mutual RTT — one metro. A pod of
20 × 12 GB = 240 GB hosts one 235B replica, or one 405B, or 2 × 70B, or 13 × 32B.

10,000 peers ≈ **500 pods**. Spread 100 models across them at 5 replicas each and
every model has geographic redundancy: a user is within ~25 ms of whichever model
they ask for. Aggregate memory used: roughly 60 TB, half the fleet.

## Demand is not uniform

Model popularity is Zipf-shaped. In practice the top ~5 models take most requests,
so they need more replicas (10–20 pods each) and the tail gets one or two. The
control-plane job is: pin hot models resident, evict cold ones, and pre-warm on
trend. Serving capacity is not the constraint — 10k users at 5 % concurrency is
~500 requests; a 235B-A22B at 5 tok/s is ~220 GFLOP/s each, so ~110 TFLOP/s total,
about one pod's worth of GPUs. **At this scale the network is memory- and
logistics-bound, not compute-bound.**

## Cold start is the real cost

| model | bytes to a pod | @20 Mbps | @100 Mbps |
|---|---|---|---|
| 32B | 17 GB | 1.9 h | 23 min |
| 235B-A22B | 125 GB | 14 h | 2.8 h |
| 671B-A37B | 355 GB | 39 h | 7.9 h |

BitTorrent-style swarms help *within* a region once one pod has the shards; they
do not help the first copy. So the practical policy is: a small pinned set of
popular models, on-disk caching of the rest, and an honest queue when a cold model
is requested.

## What the code does now

* **Model identity on the wire.** Every frame carries `model`; `unknown_model` is a
  distinct error code. A coordinator validates that a worker actually hosts the
  model and layer range before joining it to a pipeline.
* **Multi-model workers.** `mesh.worker --share id=/path:start:end` (repeatable)
  lets one process host shards of several models, so a machine is not wasted when
  its user is not asking for the one model the pod was built around.
  Test: `test_one_worker_hosts_shards_of_two_models`.
* **One model per pipeline** is enforced, so a stage cannot silently mix
  checkpoints with different tensor layouts.

## What is still missing

1. **Placement planner**: pack (model, layer range, replica) onto peers given
   memory, RTT and popularity. Nothing schedules yet — plans are hand-written.
2. **Shard distribution**: manifests, hashing, integrity checks, swarm download,
   on-disk cache with eviction. Weights arrive by `hf download` today.
3. **Routing**: given a model id and a user's location, choose the nearest healthy
   replica and a pipeline inside it.
4. **Eviction/pre-warm policy** driven by request counts.
5. **Sampled verification across independent peers** — replicas currently mirror
   per stage, which is what a pod can afford, but independent assignment is what
   makes collusion detectable.

Items 1–3 are the "CDN control plane"; none of them require new model math, and all
of them fit the protocol as it stands.
