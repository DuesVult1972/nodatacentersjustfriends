# Device rules

The rules every friend's device lives by, from opening the page to leaving.
Written 2026-11-25 from what the code does (`mesh/fleet.py`, `mesh/host.py`,
`mesh/webbk.py`, `mesh/friends.py`). Where the code and a rule disagree, the rule
is marked **GAP** and listed at the end; each gap becomes a fix plus a simulator
scenario (`scripts/simfleet.py`), and nobody is invited until every scenario passes.

Status marks: **OK** = the code does it and a simulator scenario proves it ·
**CODE** = the code does it, no scenario yet · **GAP** = the rule is not met.

## The five principles

1. **Through the page only.** A device joins by opening the public page in a
   browser. No app, no install, no local address.
2. **No device holds the whole crew model.** The host plans slices; each device
   runs a contiguous range of layers. The host keeps the input and output layers.
3. **Never crash a phone twice.** A failed load is cheap for a PC and expensive
   for a phone (Safari shows its own error page after two kills, and only a
   person can reload it). Limits are learned once and shared with identical devices.
4. **Answers never come back wrong.** A device problem may make an answer slow or
   fail, but never silently change its words.
5. **The page heals itself.** Every recovery (Wi-Fi blip, host restart, sleeping
   screen) happens without anyone touching the device.

## The life of a device

### 1. Join

| | |
|---|---|
| Rule | A device opens the page with an invite and connects to the host over a WebSocket. It sends a stable device id, its screen size, the slices it already has saved, and a crash marker if its last load was killed. |
| Host does | Gives it a name from what the page can see ("iPhone 12/13", "#2" on a clash). The same device id reconnecting keeps its old name and seat, and its old connection is closed. Records any crash marker as a learned limit (rule 6). |
| Friend sees | "connecting as …" with the saved slices listed. |
| Status | OK (`basic`, `crash_learns`) |

Public-side limits: at most 8 connections per address, 200 in total, and 3
running jobs per address (`mesh/public.py`).

### 2. Check

| | |
|---|---|
| Rule | Each new device is checked once: GPU type (WebGPU, WebGL or CPU), a **memory test (spike)**, the time per layer, and 5 pings for the round trip. The result is kept by device id, so a reconnect is not checked again. A device that joins while the crew is already running is checked at once, not when a seat falls empty. |
| Memory test | The page allocates memory step by step (GPU buffers on WebGPU, page memory on WebGL and CPU) up to its ceiling, and plans on 80% of what it held. Before each step it writes a marker: if the browser kills the page, it reopens knowing the size and stays below it for a day. The host sends what a real share needs (rule 3); a device whose ceiling is already below that only tests one layer's worth, so its tab isn't risked for nothing. Since 11-25 every backend runs the test (WebGL and CPU devices used to have none, and their limits were learned by crashing loads). |
| Host does | Turns the memory test into a layer budget, then lowers it by what this device, or an identical one, has crashed at (rule 6). A device that connects but cannot compute becomes a standby with 0 layers. |
| Timers | probe 120 s total, 60 s of silence ends it |
| Status | OK (`basic`, `spike_decides`) |

### 3. Who carries layers (Decision #180)

| | |
|---|---|
| Rule | A device carries layers only if it holds a **real share**: at least 5% of the model's layers (2 of 28, 5 of the 235B's 94). It must also **keep up**: no more than 8× slower per layer than the fastest device holding a real share. No slice is ever smaller than the minimum. A device below either line never carries layers, even when the pool is short of memory: the host waits for a strong device rather than build a fragile chain. Weak devices stay connected as **helpers**: they keep layer pieces for others (rule 4b) and check the crew's math (rule 5b). |
| Why | Every device in the chain adds one internet trip to every word, plus its own risk of dropping. An old phone holding about 1% of the model costs more than it gives. |
| Decided by | The **memory test**, seconds after joining: a device that can't hold a real share is told it's a helper at once (`device_weak`) and is never sent a load. Nothing has to load and fail first. The speed half is relative to the pool, so the plan decides it, also before any load. |
| Settings | `NODATACENTERSJUSTFRIENDS_MIN_SHARE` (0.05), `NODATACENTERSJUSTFRIENDS_SPEED_FACTOR` (8) |
| Status | OK (`spike_decides`: weak devices decided 0.1–2.1 s after joining, none loaded; `tonight`, `pooled_235b_shape`) |

### 3b. Seat or standby

| | |
|---|---|
| Rule | Once enough devices are connected and nothing has changed for 3 s, the host plans who runs which layers: the fastest chain within every device's limit and rule 3. It never plans a device above what an identical device crashed at. Devices the plan doesn't need wait as **standbys**. If everyone connected together can't hold the model, the host says how many layers short it is, and how many connected devices are too small or slow, then waits. |
| Host does | Prefers giving each device a slice it already has saved, so there's no download. |
| Friend sees | Serving, or standby. |
| Status | OK (`basic`, `waits_for_more`) |

### 4. Load

| | |
|---|---|
| Rule | The device downloads its slice (each slice is checked by SHA-256), loads it layer by layer, and says if it has to stop early ("partial: N") instead of dying. A slice it already has is reused. A load that goes quiet for 45 s is dropped. |
| Host does | All devices load at once. A device that drops while loading makes the host re-plan with whoever is still connected. A device that stops early is re-planned with the layers it proved it can hold. |
| Status | OK (`drop_during_load`, `freeze_during_load`, `crash_learns`) |

### 4b. Seeding (helpers keep pieces for others)

| | |
|---|---|
| Rule | Helpers keep the crew's layer pieces in **storage** (not memory), up to 2 copies of each layer, assigned by free space. A loading device is told which helpers hold each of its layers and takes them over a direct WebRTC link; the host only relays the two short connection messages. Every piece is still checked by SHA-256, so a bad copy costs time, never correctness. Any trouble (no link, a stall over 15 s, a bad checksum) falls back to the host's own download. Devices that carry layers are never asked to hand pieces over (their link is busy with answers). |
| Host's upload | A layer nobody holds gets one helper copy from the host; further copies go helper to helper. A helper's math check downloads the same pieces, and those count as copies. After that, a replacement, a reload or a new friend loads with **0 bytes from the host**. Pieces are per layer, so a new plan with different ranges reuses them. |
| Outside service | STUN (`stun.cloudflare.com`) tells two homes how to reach each other. It sees addresses only, never layers or prompts. `NODATACENTERSJUSTFRIENDS_ICE` changes or removes it. Two devices behind strict routers can't link; they use the host. |
| Settings | `NODATACENTERSJUSTFRIENDS_SEED_COPIES` (2), `NODATACENTERSJUSTFRIENDS_SEEDING=0` turns it off |
| Status | OK (`seeding`: replacement loaded 95 MB from helpers, 0 from the host; `bad_seed`: every corrupt piece caught, fell back to the host) |

### 5. Serve

| | |
|---|---|
| Rule | The host sends a heartbeat to every device every 15 s, also while it loads. A page that hears nothing for 45 s closes the connection and rejoins by itself. A device that has served real work gets crew access, and keeps it for 30 minutes while it reconnects. |
| Status | OK (`silent_connection`). Heartbeat and access: CODE. |

### 5b. Math check

| | |
|---|---|
| Rule | When a device loads a slice, and every 15 minutes while no answer is running, a few input rows go through its slice in a session named like any real one. The rows are ones it really received recently (shuffled), topped up with random rows, so a dishonest device can't recognise a check (the old fixed input was in the public code). A **helper** computes the same slice one layer at a time from its own copies (only one layer in memory) and the results are compared. If they agree, that's the verdict, with no host work. If they disagree, or no helper is free, the host computes its own reference and bans whoever is wrong, device or helper. Wrong = dropped, no layers or helper jobs for a day. An error, such as the device being busy, is skipped and retried next round. |
| How | The host's reference is computed one layer at a time on its CPU; for mixture-of-experts layers only the routed experts are dequantized (about 1 s per 30B layer). Thresholds: cosine ≥ 0.99 and relative error ≤ 0.15 (honest simulated devices: 1.0 and 0.0005). The helper that keeps a range checks it, so its pieces are already there. |
| Privacy | A helper sees a few activation rows from the stage it checks, the same kind of data each device in the chain already sees. No prompts or answers are stored on any friend's device. |
| Window | A new slice serves while its first check runs (seconds with a helper or on the host). |
| Status | OK (`lying_device`; `helper_checks`: a lying device and a lying helper both banned, honest ones not) |

### 6. Learned memory limits

These are stored per device id **and** per model, and survive host restarts
(`~/.nodatacentersjustfriends/device_limits.json`).

- **The page was killed while loading layer N:** the device gets one layer
  fewer than the layer it died on, from then on. When the page knows the exact
  layer, that number is precise.
- **Phones and other small devices** (best ever under 8 layers): the first kill
  teaches at once.
- **Big devices** (best ever 8 or more): a failure at or below their best is not
  trusted by itself, since reloads and Wi-Fi look the same. First strike is noted
  only, the second within a day caps them at 90% of their best, the third applies
  the strict rule.
- **A load that fails twice at the same size, with no crash report,** is treated
  as a crash.
- **A device that dies within 60 s of a load finishing** counts as a failed load
  at that size, twice = a limit. The load completed, so it leaves no crash
  marker; this is the only way to learn a device that dies on its first piece of
  work. A page that reconnected by itself doesn't count.
- **Not counted against the device:** errors on the host's side (HTTP 5xx,
  shard manifest), a load that stalls without dropping, and a single slowdown.
- **Identical devices share the lesson:** same kind and same model, so three
  identical iPhones don't each have to crash.
- **Climbing:** a device that loaded its best size cleanly twice is offered a
  bit more next time. A lesson expires after 24 h and the device is tried again
  at full size.

Status: OK (`crash_learns`, `tonight` both evenings: 0 crashes on the second).

### 7. Drop and come back

| | |
|---|---|
| Rule | A serving device that drops keeps its seat for **30 s** (grace). If it comes back, it gets the same layers again, already saved, so there's no download. After 5 s, a standby that can hold those layers may take the seat, fastest first. If nobody can take it after 30 s, the host re-plans with everyone connected. |
| Page does | Reconnects after the host is back. Same code version: it rejoins. New code: it reloads first to get it. Retries every 4 s, backing off to 60 s after 3 failures. |
| Friend sees | "lost touch with the host; reconnecting" or "host gone; reloading as soon as it is back"; "failed N times in a row; next try in N s". |
| Status | OK (`standby_takes_seat`, `leave_replans`). Mid-answer: see rule 8. |

### 8. An answer in flight when a device drops

| | |
|---|---|
| Rule | The answer **waits** for the seat to fill again, by the same device, a standby or a re-plan. It then replays the conversation so far through the new chain and carries on, with the words unchanged (principle 4). The base wait is grace plus load idle (30 + 45 = 75 s). It keeps waiting past that as long as the crew is visibly fixing things: a replacement loading with progress, or a re-plan under way, up to 15 minutes. The same holds when a device drops just before an answer starts, or during its replay (up to 3 recoveries per step). |
| Friend sees | "a device dropped; the crew is reloading its part" while it waits past the base wait. |
| Status | OK (`mid_answer_loss`, `slow_replacement`: waits 36 s for a 30 s load; fails with the fix off, `tonight`) |

### 9. Leave

| | |
|---|---|
| Rule | Closing the tab is the same as a drop that never comes back (rule 7). Saved slices stay on the device; one unused for a day is deleted the next time the page opens. A normal close clears the crash marker, so a closed tab is never learned as a crash. |
| Status | CODE |

### 10. Seats full

| | |
|---|---|
| Rule | A device that joins when every seat is taken waits as a standby. There is one host mode, the fleet. The old fixed-count mode was removed 11-25. |
| Status | OK (`standby_takes_seat`) |

## Timers

| What | Value | Where |
|---|---|---|
| Heartbeat from the host | every 15 s | `Fleet._heartbeat` |
| Page gives up on a silent connection | 45 s | `webbk.js` watchdog |
| Quiet time before planning | 3 s | `--settle` |
| A dropped device keeps its seat | 30 s | `--grace` |
| A standby may take a seat after | 5 s | `Fleet._supervise` |
| A load that goes silent is dropped after | 45 s | `--load-idle` |
| An answer waits for a seat | 75 s, longer while the crew is recovering (max 15 min) | `FleetPipelineMixin.recover`, `RECOVER_MAX_S` |
| Math check repeats while idle | every 15 min | `CHECK_EVERY_S` |
| A device that failed the math check | no layers for 24 h | `BAD_MATH_TTL` |
| A death this soon after a load is a failed load | 60 s | `LOAD_SETTLE_S` |
| A helper's link that sends nothing | given up after 15 s (host download instead) | page `fetchPiece` |
| Seeding round (new pieces for helpers) | every 15 s with the heartbeat | `Fleet._seed_round` |
| A learned limit expires after | 24 h | `CRASH_TTL` |
| Crew access kept while reconnecting | 30 min | `RECENT_S` |
| Page retry after the host goes away | 4 s, backing off to 60 s | `PAGE_RETRY_MS` |
| Unused saved slice deleted after | 24 h | `SLICE_TTL_MS` |

## Gaps

Fixed on 11-25. Each one has its scenario in `scripts/simfleet.py`:

1. ~~An answer failed when a device reconnected as it started~~ FIXED. The real
   cause: a device that died right after loading was never learned and kept its
   seat. Deaths after loading now count, a dead stage at publish forces a
   re-plan, and the pre-answer check and the replay both wait and retry. (`tonight`)
2. ~~A silent connection never rejoined~~ FIXED. It was a simulator bug: its
   silence didn't reach the page's watchdog. The real page rejoins in 45 s.
   (`silent_connection`)
3. ~~Nobody checked a device's math~~ FIXED: rule 5b. (`lying_device`)
4. ~~Slow replacements failed long answers~~ FIXED: rule 8. (`slow_replacement`)
5. ~~Two host modes~~ FIXED: the fleet is the only one.
7. ~~Scale untested~~ FIXED: `pooled_235b_shape`, 8 devices plus the host on
   +50 ms each way, a mid-answer drop and a device leaving.
8. ~~`concurrent` not run since 11-21~~ FIXED: passes, 2.1× total throughput at
   4 chats.

Still open:

6. **What the friend sees in the app is not checked against these rules.** The
   page messages above are the device page's own; the friends app shows its own
   states.
9. ~~Weak devices have no job yet~~ FIXED 11-25: helpers seed (rule 4b) and check
   math (rule 5b). Decided by the memory test, not by failed loads (rule 3).

Known limits of the 11-25 builds:

- First evening: the host uploads each layer to the device that runs it **and** once to a
  helper. That's 2× the upload of no seeding on night one; every load after is free.
- A helper keeps only what fits its storage (Safari gives a site about 1 GB, about 3 pieces
  of the 30B and none of the 235B's 1.3 GB layers). Old laptops and desktops are the
  real seeds for big models.
- Strong devices on WebGL/CPU now get their limit from the memory test too. A page that
  passes the test and still dies loading (seen 11-16) is learned from the crash, as before
  (`crash_learns`).

## The gate

Nobody is invited until:

- every scenario in `scripts/simfleet.py` passes, including new ones for
  gaps 3, 4 and 7, on the cleaned-up code;
- gaps 1–6 are fixed or have Butch's sign-off to wait;
- this document matches the code, re-checked after the fixes.
