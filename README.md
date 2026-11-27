# No Data Centers, Just Friends

**Frontier-class AI that runs on people's own devices instead of a data center.**

Open the site, press **Contribute**, and your browser lends its graphics chip to a crew of
other people's devices that together run a model no single one of them could hold. Anyone
can ask the crew a question. Nothing to install: closing the tab stops it.

- One big model is split by layers across many browsers (WebGPU, with WebGL/CPU fallbacks).
- Any capable device can be the crew's **host** (the coordinator). The role moves on its own
  to the best device, and back when that device leaves.
- When one crew is full, the next devices start **another crew**: more copies of the model,
  more people served at once.
- Devices download their layers straight from Hugging Face's public copy of the model,
  checked byte for byte against the model's checksums.

## Where it stands (2026-11-27)

Working, on real home devices across the public internet:

- **Qwen3-30B-A3B** (int4) split across browsers: an RTX PC and Macs (M3, M4); weaker
  devices such as phones pass files to each other and double-check the math.
  Answers match the reference implementation exactly.
- Real benchmarks, 30B, total words per second with 1/2/4/8 people asking at once:
  RTX PC alone 3.95 / 6.11 / 9.08 / 8.84; RTX + Mac mini M4 2.89 / 5.26 / 9.34 / 9.18.
  **One crew tops out near 9 words/s.** More people means more crews, which is what the
  crews/directory design is for.
- Host election and handover between browsers, recovery when devices or the host drop,
  hidden tabs keep working, deploys reach running pages.

Not there yet: the 235B and larger models have not run; privacy from workers (they see the
activations of your conversation); contribution rewards beyond "contributors go first";
the meeting point is one Cloudflare service. See **[docs/ROADMAP.md](docs/ROADMAP.md)** for
the full checklist with an honest status per item.

## How it works

**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: the meeting point, the directory and
crews, the host lease, how a crew plans who runs which layers, the wire protocols.
**[docs/DEVICE_RULES.md](docs/DEVICE_RULES.md)**: how devices join, get tested, serve, drop
and come back. Want to help? **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Run it

Two ways to host, both live today:

```bash
# 1. the page host (the direction): the site and meeting point on Cloudflare
python3 scripts/export_page.py         # writes meet/public (page, device code, Hugging Face recipes)
cd meet && npx wrangler dev --local    # local; `npx wrangler deploy` to publish
#    secrets: INVITE, OWNER_KEY, FILES_TOKEN (wrangler secret put)

# 2. the Python host (today's main site and the model-file source)
bash scripts/host.sh start             # host + tunnel + memory watchdog
bash scripts/host.sh status
```

## Test

```bash
node scripts/credit_test.mjs           # contribution credit at the host
node scripts/reserve_test.mjs          # the host carries layers only when needed
node scripts/fairqueue_test.mjs        # fair share at the host
node scripts/crews_test.mjs            # many crews: placement, routing, merges (local meeting point)
node scripts/meet_reconnect_test.mjs   # deploys and stalled hosts (local meeting point)
# with a test host on :8795 (models/Qwen3-0.6B):
node scripts/pagefleet_test.mjs  http://127.0.0.1:8795 /tmp/qm-sim/reference.json
node scripts/contribute_test.mjs http://127.0.0.1:8795 /tmp/qm-sim/reference.json
make test                              # Python unit tests (~10 GB RAM peak)
```

## Where things are

| Path | What |
|---|---|
| `meet/src/index.js` | the meeting point: invite gate, one Durable Object per crew (host lease, WebRTC signalling) |
| `meet/src/directory.js` | the directory: which crew a device joins, where questions go, merges |
| `mesh/static/contribute.mjs` | the Contribute button: takes the role the lease gives (host / device / visitor), fair share |
| `mesh/static/meetclient.mjs` | a page's side of the meeting point (reconnects, lease renewals in a worker) |
| `mesh/static/pagefleet.mjs` | the host role in a page: measure devices, plan, load, re-plan, upgrade |
| `mesh/static/pagehost.mjs` | the host's model edges (input/output layers), the chain of device stages |
| `mesh/static/planner.mjs` | which device runs which layers |
| `mesh/webbk.py` | the device engine (WebGPU / WebGL / CPU shaders + device page code) |
| `mesh/hubrecipe.py` | building layers from Hugging Face's files, byte-identical |
| `mesh/host.py`, `mesh/fleet.py` | the Python host (the original design, still the main site) |

## License

Not chosen yet. Until a license is added, all rights are reserved by the author.
