# Roadmap

**Mission:** give anyone access to frontier-class AI through a self-organizing network of
consumer devices, without dependence on centralized data centers.

This is the whole product, not a list to finish before publishing. Status as of 2026-11-27 (night, after the old host retired):
✅ working on real devices · 🟡 partly there (what's missing is noted) · ⬜ not started.

## 1. Core infrastructure
- 🟡 Genuine distributed frontier-class inference: the 30B model runs split across home devices; 235B not yet run
- ✅ Operation across the public internet (WebRTC between homes, Cloudflare meeting point)
- ✅ Cross-platform browser computation (WebGPU, WebGL and CPU paths)
- ✅ Heterogeneous hardware (RTX PC and Apple M3/M4 in one crew; phones as helpers)
- ✅ Automatic hardware benchmarking (memory test, speed per layer, round trip)
- ✅ Automatic model partitioning and distribution (planner + Hugging Face direct download)
- 🟡 No permanent central coordinator: the host role moves between browsers; the meeting point and directory are still one Cloudflare service
- ✅ Automatic device discovery and assignment (directory places devices in crews)

## 2. Scaling
**Model size**
- 🟡 30B ✅; 70B / 235B / 1T+ need more memory per crew (crews already size themselves to the model)
- ✅ Crews assembled from the model's memory need
- 🟡 MoE ✅ (Qwen3-30B-A3B); dense models need their own recipes

**Model diversity**
- 🟡 Model registry: one directory per model (11-27); crew names and the files origin still assume one model per site
- 🟡 Run different models at once: crews, files and directory per model; two models at once pass locally (`models_test`); only one model is served live
- ⬜ Deploy models by demand
- 🟡 Users choose their model: picker in the bare page; not yet in the friends app
- ⬜ Reclaim resources from inactive models

**Model replication**
- ✅ Multiple independent crews of the same model (directory, 11-27)
- ✅ New crews start automatically when the existing ones are full
- ✅ Visitors go to the least busy ready crew
- ✅ Crews left short of memory merge
- ✅ Downloaded weights reused (saved on the device, checked, shared between devices)

**Network capacity**
- 🟡 Scale to 100,000+ devices: one directory per model (11-27); splitting by region not built
- 🟡 Thousands of crews and users: the design allows it; tested with a handful
- 🟡 Redistribute hardware by demand: merges, and visitors go to the least busy crew; moving devices between models waits for a second model
- ⬜ Decentralized scheduling at scale

## 3. Performance
- 🟡 Usable speed: ~4 words/s for one person, ~9 in total per crew (30B)
- ✅ Concurrent answers and batching
- 🟡 Minimize idle computation (hidden tabs work; idle crews don't pick up other work)
- 🟡 Network latency: chain mode and plans weigh round trips; still one hop per device per word
- ✅ Slow devices kept off fast crews (they carry nothing, or seed and check math instead)
- 🟡 Throughput grows with compute: yes across crews; not within a crew past ~4 answers
- ✅ Efficient model loading (byte ranges from Hugging Face, saved layers, no re-download)
- ⬜ Cache and reuse conversation context across questions
- 🟡 Optimize time to the user's goal (Scout answers small questions, crew jobs for big ones)

## 4. Contribution and fairness
- 🟡 Verified useful computation: math spot checks; credit counted by the host that ran the chain, never by the device (11-27)
- ✅ Devices pooled by capability (memory test, speed, crews)
- 🟡 Contributors first: contributors go first in line at their crew's host (11-27); credit is now counted, but doesn't buy faster crews yet
- ⬜ Proportionate performance for slower contributors
- ⬜ Combine one person's devices into one contribution
- ✅ Weaker devices get other useful work: keeping layer pieces for others, checking math (`parity_test`, `mathcheck_test`)
- ✅ Hardware with no net benefit carries nothing
- 🟡 Prevent contribution spoofing: devices can't credit themselves (only the lease holder's count is accepted); a dishonest host could still inflate counts
- ✅ No one user monopolizes a crew (one running + one waiting each)
- ✅ Frontier access regardless of hardware (visitors can ask)

## 5. Resilience
- ✅ Recover from worker disconnections (re-plan; answers restart)
- ✅ Recover from host failure (lease moves; graceful handover)
- ✅ Redistribute interrupted work
- 🟡 Preserve conversation state: answers restart from the beginning on a new chain
- ✅ Detect unstable devices: probation after drops, mass drops exempt (`parity_test`)
- ✅ Fluctuating bandwidth and availability (background tabs, reconnects, deploys)
- 🟡 No single point of failure: a crew keeps answering through a meeting-point outage (`outage_test`); the meeting point is still one service
- ✅ Devices that can't link directly (home networks) link through the meeting point (`RELAY=1 contribute_test`)
- ✅ A meeting point left on old code by a deploy restarts itself on the new code (version stamp)
- 🟡 Memory limits: computers climb to their real limit (`climb_test`); spill detection live (live: RTX 18 GB, Mac 10 GB, where they really are)

## 6. Intelligence
- ✅ Original model quality (answers match the reference exactly)
- ⬜ Scout: fast local assistant. OFF since the old host retired: no public 4-bit Qwen3-1.7B in the packing devices read (the community AWQ copies use zero points); routing and on-device Scout code are built
- 🟡 Deep Brief in the page: plan, waves of 4 parts at once, one brief, changes (`pageapp_test` with a stand-in crew); not yet run on the live crew
- ⬜ New information during a running job
- 🟡 Persistent conversation context (per session)
- ⬜ Web research, files, tools: gone with the old host (browsers can't fetch other sites; needs the meeting point to fetch)
- ✅ Scout never stands in for the crew

## 7. User experience
- ✅ Frictionless onboarding (a link and one button)
- ✅ One conversation interface
- ✅ Automatic background resource management
- 🟡 Productive during long jobs: place in line, jobs keep running while you browse other chats (the app's jobs board runs in the page)
- 🟡 Beautiful answers (Markdown, tables, code); charts not yet
- 🟡 Job progress shown
- ✅ Live network visualization: `/network` page (crews, memory vs need, who's answering, words written) (11-27)
- ✅ Notifications when an answer finishes in a background tab (11-27; iPhones only for installed web apps)
- ✅ Contribution statistics: "this device has helped write N words" on the page, stored by the directory (11-27)
- 🟡 Scout personality and branding (fox art, name)

## 8. Security and privacy
- 🟡 Protect conversations from untrusted workers: computers keep their words (first and last layer on the asker's device, straight to the chain, 11-27); phones opt in (4-bit copy + exact rows); devices still see the numbers in the middle ([PRIVACY.md](PRIVACY.md))
- ✅ Computational integrity: math checks against another device, bulk-aware measure, checks shaped like real chain traffic (`mathcheck_test`)
- ✅ Detect malicious participants: bans for a day kept by the meeting point; cheaters hiding inside the chain found by leaving devices out (`mathcheck_test`)
- ✅ Sandboxed worker execution (browser sandbox)
- ✅ Model weight integrity (SHA-256 per layer)
- 🟡 Protect contributor identities and locations: the page says plainly that linked devices see your internet address (11-27); hiding it needs a relay (TURN) server
- ✅ Contributor control: lend all, half or a quarter of the device; close the tab to stop (11-27)

## 9. Open source and adoption
- ✅ Clear mission and README
- 🟡 Working public demo (invite-only test)
- ✅ Reproducible benchmarks (`scripts/bench_concurrency.py`)
- ✅ Architecture and protocols documented ([ARCHITECTURE.md](ARCHITECTURE.md))
- 🟡 Modular codebase: one host design live (the page host); the retired Python host is still in the repo as the test file server (bloat plan in AUDIT_2026-11-27.md)
- ⬜ License (owner's decision)
- ✅ Transparent limitations (this file)
- ✅ Public roadmap (this file)
- ✅ Easy onboarding for developers: [CONTRIBUTING.md](../CONTRIBUTING.md), every test runs on one computer (11-27)

## The old host is retired
The Python host was retired on 11-27 (the page host runs the site). What it did that the page host still doesn't is in [PARITY.md](PARITY.md).

## Decisions to settle before outside developers join
1. **Scaling:** crews + directory (built 11-27). Next: one directory per model/region, and moving devices from idle crews to busy ones.
2. **Reciprocity:** contributors go first today. Next: verified contribution credit (work done, checked) → access to faster crews.
3. **Decentralization:** the meeting point is the last central piece. Options: several meeting points that share state, or hosts that also act as meeting points for their region.
