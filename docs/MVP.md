# MVP: your two devices plus a friend's gaming PC, over the internet

This is the smallest setup that is genuinely useful and genuinely distributed:
your Mac as coordinator + worker, one or two friends' machines as workers, joined
over the internet. No portal, no discovery, no accounts — a JSON file, a token and
a reachable port.

## 1. One-time setup on every machine

```bash
python3.12 -m venv .venv                  # 3.10+ is fine
./.venv/bin/pip install torch transformers safetensors numpy
./venv-fetch-model.sh                     # ~1.5 GB, identical bytes everywhere
```

On an NVIDIA PC install the CUDA build of torch (Windows/Linux instructions on
pytorch.org); the worker picks it up with `--device cuda`. On Apple Silicon use
`--device mps`.

## 2. Start a worker on the friend's machine

The worker prints a ready line and then serves. It needs a token (≥16 chars) and
must be reachable from your Mac.

```bash
# On the friend's PC (replace the token; give each peer its own)
python -m mesh.worker \
  --model /path/to/models/Qwen3-0.6B --layers 13:28 \
  --device cuda --dtype bfloat16 --threads 4 \
  --name alex-pc --host 0.0.0.0 --port 9101 \
  --token 'PASTE_A_LONG_RANDOM_TOKEN' --model-id qwen3-0.6b
```

Layer numbers must match what the coordinator plans. The easiest way to get them
is to let the coordinator assign by weight and then read them out of `doctor`
(step 4) — or pin them explicitly in `nodes.json` and pass the same range here.

### Reaching it from the internet — pick one

**A. Tailscale (recommended for the MVP).** Install on both machines, sign in to
the same tailnet, then use the friend's 100.x address and the tailnet hostname as
`host`. WireGuard encrypts the link, so no TLS configuration is needed, and there
is no port forwarding, no dynamic DNS, no exposed port. Latency is typically
10–40 ms depending on distance.

**B. Port forward.** Forward TCP 9101 on the friend's router to their PC, and put
their public IP (or DDNS name) in `nodes.json`. This exposes the port to the
internet, so use TLS:

```bash
openssl req -x509 -newkey ed25519 -nodes -days 365 -subj "/CN=alex-pc" \
  -keyout key.pem -out cert.pem
python -m mesh.worker ... --tls-cert cert.pem --tls-key key.pem
```

and on the coordinator: `--tls-ca cert.pem` (or `--tls-insecure` while testing).
Note that the worker's token is a bearer secret: without TLS it crosses the
network in plaintext.

**C. Nothing.** If neither is possible, the peer is unreachable. There is no relay
or NAT traversal yet; that is real work, not a config flag.

## 3. Describe the cluster on your Mac

`nodes.json`:

```json
{
  "model_id": "qwen3-0.6b",
  "model_path": "models/Qwen3-0.6B",
  "dtype": "float32",
  "coordinator_device": "mps",
  "nodes": [
    {"name": "mac",   "local": true, "device": "mps", "weight": 2.0, "memory_gb": 12},
    {"name": "alex-pc", "host": "100.64.1.20", "port": 9101,
     "token": "PASTE_ALEX_TOKEN", "weight": 3.0, "memory_gb": 20},
    {"name": "sam-mac", "host": "sam.tailnet.ts.net", "port": 9101,
     "token": "PASTE_SAM_TOKEN", "weight": 1.5, "memory_gb": 10}
  ]
}
```

* `weight` sets how many layers the peer gets; it should track measured speed, not
  raw TFLOPS. Start equal, then fix it from `doctor` output.
* `layers: [13, 28]` pins a range instead of assigning one.
* `memory_gb` is a budget check: 80 % of it must cover that peer's layers.
* `latency_ms` is only used to *model* a delay in experiments; real latency comes
  from the network.

## 4. Check the cluster before you trust it

```bash
python -m mesh.cli doctor --nodes nodes.json
```

```
| node | layers | device | rtt | forward | status |
|---|---|---|---|---|---|
| mac | 0:13 | mps | — | — | local |
| friend-pc | 13:28 | cpu | 1.44 ms | 22.47 ms | ok |

Estimated per-token cost: 22.5 ms compute + 1 hops.
At 25 ms/hop the pipeline floor is 47 ms (21.1 tok/s).
```

The doctor connects, verifies that each peer hosts the assigned model and layer
range, measures round-trip time, runs one real forward per peer, and refuses to
report success if any node is unreachable or misconfigured. Run it after every
change — it catches the three failures that actually happen: wrong layers, wrong
token, peer not reachable.

## 5. Serve

```bash
python -m mesh.cli chat --nodes nodes.json \
  --prompt "Explain what a peer-to-peer inference pod is." --max-tokens 64
```

The coordinator embeds and samples; the local node runs its range in-process; the
friends' GPUs run theirs. `--evidence run.json` writes per-token timings and
per-device work counts.

## What to expect

| link | RTT/hop | 3 hops + compute | practical |
|---|---|---|---|
| same LAN | 0.5–2 ms | ~40 ms/token | ~25 tok/s |
| same city (fiber) | 5–15 ms | ~60–90 ms | ~12–16 tok/s |
| same country | 20–40 ms | ~100–160 ms | ~7–10 tok/s |
| cross-continent | 120–200 ms | ~400–650 ms | ~1.5–2.5 tok/s |

Keep the number of hops small. Two or three machines is a good MVP; splitting more
finely adds latency faster than it adds memory.

## Operational notes

* **Restarting a worker invalidates its KV cache.** The coordinator rebuilds the
  session from the token prefix on failover, so keep a replica on another peer if
  you care about interruptions.
* **Peers sleep.** A laptop that suspends drops the session; `doctor` will show it
  as failed on the next run.
* **The model must be identical everywhere** — same repository, same revision,
  same tokenizer. There is no checksum verification in the MVP yet; compare
  `model.safetensors` sizes/hashes by hand.
* **Read the threat model.** Workers see the activations they process. Use people
  you trust, on encrypted links.

## Next after this works

1. Shard checksums and a manifest, so a peer can prove it hosts the right weights.
2. Discovery/pairing (mDNS on LAN, a one-time code for friends) instead of editing
   JSON.
3. Replica-aware planning for failover across peers.
4. A relay for peers behind symmetric NAT, which is the only way past case C.
