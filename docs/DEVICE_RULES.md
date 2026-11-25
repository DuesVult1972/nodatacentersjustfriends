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
| Rule | Each new device is checked once: GPU type (WebGPU, WebGL or CPU), a memory test, the time per layer, and 5 pings for the round trip. The result is kept by device id, so a reconnect is not checked again. A device that joins while the crew is already running is checked at once, not when a seat falls empty. |
| Host does | Turns the memory test into a layer budget, then lowers it by what this device, or an identical one, has crashed at (rule 6). A device that connects but cannot compute becomes a standby with 0 layers. |
| Timers | probe 120 s total, 60 s of silence ends it |
| Status | OK (`basic`) |

### 3. Seat or standby

| | |
|---|---|
| Rule | Once enough devices are connected and nothing has changed for 3 s, the host plans who runs which layers: the fastest chain within every device's limit. It never plans a device above what an identical device crashed at. Devices the plan doesn't need wait as **standbys**. If everyone connected together can't hold the model, the host says how many layers short it is and waits. |
| Host does | Prefers giving each device a slice it already has saved, so there's no download. |
| Friend sees | Serving, or standby. |
| Status | OK (`basic`, `waits_for_more`) |

### 4. Load

| | |
|---|---|
| Rule | The device downloads its slice (each slice is checked by SHA-256), loads it layer by layer, and says if it has to stop early ("partial: N") instead of dying. A slice it already has is reused. A load that goes quiet for 45 s is dropped. |
| Host does | All devices load at once. A device that drops while loading makes the host re-plan with whoever is still connected. A device that stops early is re-planned with the layers it proved it can hold. |
| Status | OK (`drop_during_load`, `freeze_during_load`, `crash_learns`) |

### 5. Serve

| | |
|---|---|
| Rule | The host sends a heartbeat to every device every 15 s, also while it loads. A page that hears nothing for 45 s closes the connection and rejoins by itself. A device that has served real work gets crew access, and keeps it for 30 minutes while it reconnects. |
| Status | Heartbeat and access: CODE. Rejoin after silence: **GAP 2** (`silent_connection` fails) |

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
- **Not counted against the device:** errors on the host's side (HTTP 5xx,
  shard manifest), a load that stalls without dropping, and a single slowdown.
- **Identical devices share the lesson:** same kind and same model, so three
  identical iPhones don't each have to crash.
- **Climbing:** a device that loaded its best size cleanly twice is offered a
  bit more next time. A lesson expires after 24 h and the device is tried again
  at full size.

Status: OK (`crash_learns`, `tonight` first evening); `tonight` second evening
is blocked by GAP 1.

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
| Rule | The answer **waits**: up to grace plus load idle (30 + 45 = 75 s) for the seat to fill again, by the same device or a standby. Then it replays the conversation so far through the new chain and carries on. The words are unchanged (principle 4). |
| Status | OK when the drop lands mid-answer (`mid_answer_loss`). **GAP 1:** a device that reconnects just as an answer starts makes the answer fail with "[error: … is reconnecting]" instead of waiting (`tonight`). |

### 9. Leave

| | |
|---|---|
| Rule | Closing the tab is the same as a drop that never comes back (rule 7). Saved slices stay on the device; one unused for a day is deleted the next time the page opens. A normal close clears the crash marker, so a closed tab is never learned as a crash. |
| Status | CODE |

### 10. Seats full

| | |
|---|---|
| Rule | A device that joins when every seat is taken waits as a standby. |
| Status | CODE in auto mode. The old fixed-count mode refuses with "every seat is taken; this page will keep checking" and the page retries every 15 s. See GAP 5. |

## Timers

| What | Value | Where |
|---|---|---|
| Heartbeat from the host | every 15 s | `Fleet._heartbeat` |
| Page gives up on a silent connection | 45 s | `webbk.js` watchdog |
| Quiet time before planning | 3 s | `--settle` |
| A dropped device keeps its seat | 30 s | `--grace` |
| A standby may take a seat after | 5 s | `Fleet._supervise` |
| A load that goes silent is dropped after | 45 s | `--load-idle` |
| An answer waits for a seat | 75 s (grace + load idle) | `FleetPipelineMixin.recover` |
| A learned limit expires after | 24 h | `CRASH_TTL` |
| Crew access kept while reconnecting | 30 min | `RECENT_S` |
| Page retry after the host goes away | 4 s, backing off to 60 s | `PAGE_RETRY_MS` |
| Unused saved slice deleted after | 24 h | `SLICE_TTL_MS` |

## Gaps (step 3 fixes these before anyone is invited)

1. **An answer fails when a device reconnects just as the answer starts**
   (`tonight`: "[error: iphone-old is reconnecting]"). The error is raised
   outside the path that waits and recovers, most likely on the session reset
   or check before the first word. Fix: every pipeline call goes through the
   same wait-and-recover path (rule 8).
2. **A silent connection never rejoins** (`silent_connection`: the page should
   notice in 45 s and rejoin, and it doesn't). Fix: find out whether the page's
   watchdog fires, or whether the rejoin is refused because the host still sees
   the old connection as alive. Then make the host drop a device that hasn't
   answered a heartbeat, not only one whose send fails.
3. **Nobody checks a device's math while it serves.** Slices are checked by
   SHA-256, but a device with a bad GPU driver, or a dishonest one, can return
   wrong numbers and change the answer silently. That breaks principle 4. The
   old native path had replica checking and it was removed with that path.
   Proposal: one known test input through each device when it loads (the host
   already has `gpucheck.case_vector` and `compare`), plus an occasional repeat
   while it serves. A device that fails is dropped and its kind is flagged.
4. **Slow replacements fail long answers.** A standby taking a seat must
   download and load the slice. On a slow device that takes longer than the
   75 s an answer waits, so the answer fails even though the crew recovers.
   With the 235B's big slices this will be normal. Proposal: an answer keeps
   waiting while a replacement is still making load progress, and the friend
   sees "a device dropped, the crew is reloading its part".
5. **Two host modes.** `--plan even` (a fixed device count, the old mode) and
   `--plan auto` (the fleet, what goes online) both exist, with different rules
   for joining and for full seats. Proposal: remove `even` so there is one set
   of rules.
6. **What the friend sees in the app is not written down.** The page messages
   above are the device page's own. The friends app shows its own states, and
   they need checking against these rules so a friend always knows whether
   their device is checking, loading, serving, on standby or reconnecting.
7. **Scale is untested.** The biggest scenario is 7 simulated devices on a
   local network. The 235B's shape is 8–10 slow devices with internet delay
   and drops mid-answer. Fix: a new `pooled_235b_shape` scenario that uses the
   host's delay setting.
8. **`concurrent` hasn't run since the 11-21 load fix.** It needs a run before
   the gate counts.

## The gate

Nobody is invited until:

- every scenario in `scripts/simfleet.py` passes, including new ones for
  gaps 3, 4 and 7, on the cleaned-up code;
- gaps 1–6 are fixed or have Butch's sign-off to wait;
- this document matches the code, re-checked after the fixes.
