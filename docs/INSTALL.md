# Install and test: your Mac + a friend's gaming PC

The goal of this first test is narrow: **two machines, one model, real text over the
internet, with a number you can compare against running it alone.** Do it with
Qwen3-0.6B first (1.5 GB), even though it fits on one machine — that proves the
plumbing. Then move up to 1.7B (3.7 GB) and 4B (8 GB) where the sharing starts to
matter.

## What you need

| role | hardware | software | disk |
|---|---|---|---|
| your Mac (coordinator + worker) | Apple Silicon, 16 GB+ | Python 3.11–3.13, torch (MPS), this repo | ~5 GB for 0.6B + 1.7B |
| friend's PC (worker) | NVIDIA GPU, 8 GB+ VRAM (12–24 GB for 4B+), 16 GB RAM | Python 3.11–3.12, CUDA build of torch | ~20 GB for 4B + 8B |
| network | both on the internet | **Tailscale** on both (free) — or a port forward + TLS | — |
| accounts | — | none beyond Tailscale | — |

You do **not** need: Docker, the CUDA toolkit/compiler, Xcode, a domain, or a
Hugging Face token (Qwen3 is public).

Phones are **not** part of this test: the iOS app has never been compiled or signed
(no Xcode here). See `docs/IOS-BUILD.md` for what that requires.

## Step 1 — every machine: Python, torch, repo, model

**macOS**

```bash
git clone <repo> nodatacentersjustfriends && cd nodatacentersjustfriends          # or unzip the handoff
python3.13 -m venv .venv
./.venv/bin/pip install torch transformers safetensors numpy
```

**Windows (PowerShell, in the repo folder)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# CUDA build, not the default CPU wheel:
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers safetensors numpy
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and a GPU name. If it prints `False`, you installed
the CPU wheel and the worker will run ~20× slower.

**Model on both machines — identical repository and revision:**

```bash
python -c "from huggingface_hub import snapshot_download as d; \
  d('Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B', \
    allow_patterns=['*.json','*.txt','*.safetensors'])"
```

(On Windows use the same one-liner with `^` line continuation or put it in a file.)
Then `dir models\Qwen3-0.6B` / `ls models/Qwen3-0.6B` should show `config.json`,
`model.safetensors`, `tokenizer.json`.

## Step 2 — network: make the PC reachable

**Recommended: Tailscale.** Install on both machines, sign both into the same
tailnet. Use the PC's `100.x.y.z` address in `nodes.json`. WireGuard encrypts the
link, so no TLS setup and no port forwarding. Check with
`tailscale ping <pc-name>` — you want < 40 ms.

**Alternative: port forward + TLS.** Forward TCP 9101 on the friend's router, then
generate a cert and give the worker `--tls-cert`/`--tls-key`; the coordinator uses
`--tls-ca`. Do not skip TLS if the port is public: the worker's token is a bearer
secret.

No relay/NAT traversal exists yet — if the friend is behind CGNAT and cannot use
Tailscale, the peer is unreachable for now.

## Step 3 — who runs which layers

On the Mac, decide the split before starting anything:

```bash
python -m mesh.cli plan --config models/Qwen3-0.6B/config.json \
    --nodes nodes.json --dtype float32 --rtt-ms 25
```

For 2 nodes weighted 1 : 1.5 the answer is:

| model | Mac | PC | projected |
|---|---|---|---|
| Qwen3-0.6B | layers 0:11 | layers 11:28 | ~21 tok/s |
| Qwen3-1.7B | layers 0:11 | layers 11:28 | ~17 tok/s |

(`mesh plan` prints the exact ranges; use those, not these, once you change weights.)

## Step 4 — start the workers

**On the friend's PC** (Windows, venv active):

```powershell
python -m mesh.worker --model models\Qwen3-0.6B --layers 11:28 `
  --device cuda --dtype bfloat16 --threads 4 `
  --name gaming-pc --host 0.0.0.0 --port 9101 `
  --token "PASTE-A-LONG-RANDOM-TOKEN" --model-id qwen3-0.6b
```

* `--token`: at least 16 characters, unique per peer. Generate with
  `python -c "import secrets;print(secrets.token_urlsafe(24))"`.
* Windows will prompt to allow Python through the firewall — allow it on **private**
  networks only.
* It prints one JSON line (`worker_ready`) and then waits. It must stay running.

**On the Mac**, the coordinator runs its own layers in-process; start nothing.

> The Mac's layers use the coordinator's `device`, so make sure `nodes.json` has
> `"local": true, "device": "mps"` for it.

## Step 5 — describe the cluster on the Mac

`nodes.json`:

```json
{
  "model_id": "qwen3-0.6b",
  "model_path": "models/Qwen3-0.6B",
  "dtype": "float32",
  "coordinator_device": "mps",
  "nodes": [
    {"name": "mac", "local": true, "device": "mps", "layers": [0, 11],
     "weight": 1, "memory_gb": 12},
    {"name": "gaming-pc", "host": "100.64.1.20", "port": 9101,
     "token": "PASTE-PC-TOKEN", "device": "cuda", "layers": [11, 28],
     "weight": 1.5, "memory_gb": 20}
  ]
}
```

`dtype` here only affects the Mac's own layers; each worker uses its own `--dtype`.
The coordinator always ships float32 activations and lets the worker cast.

## Step 6 — check before you serve

```bash
python -m mesh.cli doctor --nodes nodes.json
```

You want both rows `ok`, a plausible RTT, and a forward time per peer. Then:

```bash
python -m mesh.cli chat --nodes nodes.json \
  --prompt "In two sentences, explain what a peer-to-peer inference pod is." \
  --max-tokens 64 --evidence run-2node.json
```

First run downloads nothing; it should stream coherent text. `run-2node.json`
records per-token timings and per-device work counts — that file is your evidence
that both machines actually computed.

## Step 7 — what to test, in order

1. **Loopback sanity** (Mac only, two local workers): `make demo` → coherent text.
2. **Two machines, 0.6B**: steps 4–6 → text + `doctor` green. This is the milestone.
3. **Scale the model**: repeat with 1.7B, then 4B (`dtype: bfloat16` on the Mac,
   `--dtype bfloat16` on the PC). Watch `doctor`'s forward times; if the PC's stage
   is slower than the Mac's by more than the weight ratio, the split is wrong.
4. **Pull the plug**: kill the PC's worker mid-generation. Without a replica the
   session must fail loudly, not return wrong text. With a third machine you can add
   a `"standby": true` replica and watch it recover.
5. **Compare against local**: run the same model on the Mac alone and note tok/s.
   Expect distributed to be *slower* for 0.6B; the point is capacity at 14B+.

## Troubleshooting

| symptom | cause |
|---|---|
| `code=unauthorized` | token mismatch between `nodes.json` and the worker command |
| `does not host qwen3-0.6b` | worker launched without `--model-id qwen3-0.6b` (or a different id) |
| `reports layers [a,b], plan says [c,d]` | the worker's `--layers` disagrees with `nodes.json` |
| `timed out` / connection refused | firewall, wrong IP/port, or Tailscale not up (`tailscale status`) |
| `needs X GB but declared Y` | `memory_gb` too small for the assigned layers, or too many layers per peer |
| very slow PC stage | CPU torch wheel instead of CUDA (`torch.cuda.is_available()` False), or bf16 on a CPU peer |
| `CUDA out of memory` | too many layers for the VRAM; lower the range or use int8 (Swift worker only today) |

## Security minimums for this test

* Unique token per peer, not reused from anything else.
* Tailscale (encrypted) **or** TLS; never a bare port forward with the token in
  plaintext.
* Peers you know. Workers see the activations they process — that is a real leak of
  prompt content, not a theoretical one.
* Model files are identical everywhere; there is no checksum verification yet, so
  compare `model.safetensors` sizes (and ideally hashes) by hand.

## Honest expectations

Two peers will not beat one good GPU on a small model. What this test proves is that
the pipeline, transport, KV handling, layer split and failure behaviour work across
a real network — the part that has to be right before a 14B model split over three
machines (≈10 tok/s projected) is worth trying.
