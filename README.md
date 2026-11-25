# Nodatacentersjustfriends

Pooled LLM inference on friends' devices. Each device opens the public page in a
browser (WebGPU, WebGL or CPU) and runs a slice of the model's layers; the host
holds the embeddings and output head, plans who runs what, and chains the slices
over WebSockets. No device ever holds the whole crew model.

- **Crew:** the big model, split across devices (today Qwen3-30B-A3B; target Qwen3-235B-A22B).
- **Scout:** Qwen3-1.7B on the host, answers small questions and plans Deep Briefs.

## Run

```bash
bash scripts/host.sh start     # host + tunnel + memory watchdog, online at the public page
bash scripts/host.sh status
bash scripts/host.sh stop
```

## Test

```bash
make test                                        # unit tests (~10 GB RAM peak: stop the host first)
PYTHONPATH=. .venv/bin/python scripts/simfleet.py # simulated devices end to end
```

## Where things are

| File | What |
|---|---|
| `mesh/host.py` | HTTP + WebSocket server, HostPipeline (the chain of device stages) |
| `mesh/fleet.py` | device seats: join, test, plan, load, drop, standby, re-plan |
| `mesh/planner.py` | which device runs which layers |
| `mesh/coordinator.py` | tokenizer, sampling, generation over the pipeline |
| `mesh/webbk.py` | the device-side engine (WebGPU / WebGL / CPU) |
| `mesh/friends.py`, `friends_ui.py` | the app: chat, Scout, crew jobs, device check |
| `mesh/jobs.py`, `deepbrief.py` | crew job board, Deep Brief |
| `mesh/stream.py` | speculative decoding (Scout guesses, crew checks) |

**How devices join, serve, drop and come back: [docs/DEVICE_RULES.md](docs/DEVICE_RULES.md).**

The project's running record (status, decisions, measurements) lives in the lab
repo: `Openclawlab/Projects/Nodatacentersjustfriends/STATUS.md`.

The native Swift app and TCP worker path were removed 2026-11-25; they are kept
at git tag `native-path-2026-11-25`.
