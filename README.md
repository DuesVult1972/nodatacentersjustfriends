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

## Where it stands (2026-11-28)

Live, invite-only, on real home devices across the public internet. The site runs entirely on
Cloudflare (a Worker and its meeting points) and people's browsers; there is no server of ours.

- **Qwen3-30B-A3B** (int4) split across browsers: an RTX PC and Macs; phones pass files and
  double-check the math. Answers match the reference implementation exactly in tests.
- **Scout** (Qwen3-1.7B, 4-bit) runs on a capable computer itself for quick questions.
- Every device's memory is proven by filling it and reading every byte back.
- Real benchmarks (30B, 11-27): one crew tops out near 9 words/s in total; more people means
  more crews.

Not there yet: 70B/235B, privacy from the devices in the middle (they see the numbers between
layers), rewards beyond "contributors go first", Scout for phones, and the meeting point is one
Cloudflare service. The honest list: **[docs/CHECKLIST.txt](docs/CHECKLIST.txt)** (strict: done
or not done). For visitors: the site's **/about** page.

## How it works

**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: the meeting point, the directory and
crews, the host lease, how a crew plans who runs which layers, the wire protocols.
Want to help? **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Run it

```bash
.venv/bin/python scripts/export_page.py   # writes meet/public (app, device code, recipes, Scout)
.venv/bin/python scripts/make_scout.py    # once: Scout's files (needs models/Qwen3-1.7B)
cd meet && npx wrangler dev --local       # local; `npx wrangler deploy` publishes
#    secrets: INVITE, OWNER_KEY (wrangler secret put)
```

## Test

See **[CONTRIBUTING.md](CONTRIBUTING.md)**: a small test file server, `scripts/run_all_tests.sh`
for everything on one computer, and `scripts/live_check.mjs` for the live site.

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
| `mesh/about_page.py`, `mesh/friends_ui.py` | the site's About page and the friends app |

## License

**GNU Affero General Public License v3.0** ([LICENSE](LICENSE)). You can use, change and share
it; if you run a changed version for other people (including as a website), you share your
changes under the same license. That keeps the network open for everyone.
