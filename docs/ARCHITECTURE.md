# Architecture

Status as of 2026-11-29. Everything runs in browsers plus a small Cloudflare service (a Worker
and its Durable Objects). The original Python host retired on 11-27 and was removed from the code
on 11-29 (tag `old-python-host-2026-11-29`). Model layers come from Hugging Face's public files;
the site serves the small files (model description, tokenizer, layer manifests, Scout, the
compact asking kit).

## The pieces

```
                   ┌──────────────── Cloudflare (meet/) ─────────────────┐
  browser ──GET /crew──▶ Directory (1 Durable Object)                     │
     │             │      knows every crew: devices, memory, host, load   │
     │             │            ▲ reports every few s      │ merge orders │
     └──WebSocket /meet?crew=X──▶ Meet "X" (1 Durable Object per crew)    │
                   │      host lease, WebRTC signalling, who is here     │
                   └──────────────────────────────────────────────────────┘
  browsers in crew X ◀──── WebRTC data channels ────▶ the crew's host (a browser)
  every browser ──▶ Hugging Face (layer bytes, ranges)    files origin (manifests, tokenizer)
```

- **Meeting point** (`meet/src/index.js`, class `Meet`): one Durable Object per crew. It holds
  the crew's **host lease**, passes WebRTC offers and answers between pages, and tells the
  host who joined. It never sees prompts, answers or activations.
- **Directory** (`meet/src/directory.js`): one Durable Object per model that places devices in
  crews, sends people asking questions to a crew, and keeps each device's contribution credit.
  `/network` shows its picture live.
- **Host**: a role, not a machine. Whichever browser holds the crew's lease runs the
  coordinator (`PageFleet`): it measures devices, plans who runs which layers, loads them, runs
  the model's input and output layers itself, and answers questions.
- **Devices**: browsers that carry layers (`workerMain` in `mesh/webbk.py`), linked to the host
  over WebRTC.
- **Visitors**: browsers that only ask. Their questions travel to the host over a WebRTC chat
  link, and the words stream back.

## Crews: many copies of a model

A crew is one copy of a model, split across its devices. One crew tops out near 9 words/s in
total (11-26 benchmarks), so more people need more crews, not bigger ones.

- A contributing device asks `GET /crew?dev&role=device&mem=<tested MB>&prev=<last crew>`.
  The directory keeps it in its current crew if it has one. Otherwise it goes to the crew
  still **forming**: the one whose memory is under the model's need × 1.25, closest to
  running first. When every crew is full, a **new crew** starts (`net-2`, `net-3`, …).
- A visitor goes to the **ready crew with the least load** (answers in flight + visitors).
- **Merges**: a crew short of its model's memory for 10 minutes hands its devices to the
  biggest other crew (a `move` message; the page rejoins the other crew's meeting point).
  Two half crews become one working crew.
- The first crew is `net`, and pages from before crews land there.
- Devices sent somewhere count toward that crew right away (pending), so a burst of joins
  doesn't pile into one crew.

## The host lease (one host per crew)

- Every contributing page says a **score** (`hostScore` in `meetclient.mjs`): graphics chip,
  tested memory, speed per layer, round trip, plugged in, minutes online. The owner's
  machines count ×2 until launch.
- First election waits `GATHER_MS` for candidates. The lease lasts `TTL_MS` (15 s) and the
  host renews it every third of that. Renewals run in a small **socket worker**, so a host
  busy loading layers can't lose its lease; the worker stops if the page stops beating for
  90 s.
- **Handover**: a candidate beating the host by 25% for 3 minutes makes the meeting point ask
  the host to hand over. The host finishes answers in flight (up to 2 min), then releases.
- A host whose socket drops **keeps its lease until it runs out**. A deploy closes every
  socket and the host is back within seconds, so this stops the whole crew rebuilding.
- Every message from the host carries the lease's epoch. Devices only follow the epoch the
  meeting point announced, so a host that lost the lease stops being followed at once.

## A crew's plan

`PageFleet` (`mesh/static/pagefleet.mjs`) with the planner (`mesh/static/planner.mjs`):

1. A device links in and is **measured**: a memory test, speed per layer, and 5 pings.
2. **Plan**: contiguous layer ranges per device, minimising time per word under each
   device's memory. Devices too slow to help carry no layers.
3. **Load**: each device builds its layers from Hugging Face's public files (byte ranges
   plus a small recipe, `mesh/hubrecipe.py`), checks the SHA-256, and falls back to helpers
   or the files origin.
4. **Serve**: activations pass device to device in order; the host runs the output layer
   and picks each word.
5. A device drops → re-plan without it; an answer in progress starts over on the new chain.
   A faster device joins → used only if the crew would be clearly faster (15%), after it has
   stayed 2 minutes, at most every 10 minutes.
6. **The host's own device is a reserve.** It carries layers only while the other devices
   can't hold the model. Once they can, the crew moves off it (unless that is more than 25%
   slower), leaving the host to coordinate.

## Fair share at the host

`FairQueue` (`mesh/static/contribute.mjs`): the host answers up to 4 questions at once.
Past that, questions wait in line. People whose device carries work for this crew go first,
then visitors in the order they asked. Nobody has more than one question running plus one
waiting.

## Contribution credit

The host counts, for every answer, the words each device helped write and how many layers it
carried for them (`PageFleet.takeWork`). The count rides on the host's `status` message to its
meeting point, which accepts it only from the lease holder, and goes on to the directory, which
keeps a total per device (`GET /stats?dev`). A device never reports its own work, so it can't
inflate it. A dishonest host could, which is why credit doesn't buy anything yet (see the
roadmap's reciprocity decision).

## Pages keep themselves alive

- The meeting-point socket reconnects by itself (backoff up to 30 s).
- A page on old code is told to reload when it rejoins (at most once per 10 min per tab).
- A page that pressed Contribute keeps contributing after a reload.
- Invite pages rejoin with the saved code and retry every 2 minutes.
- Hidden tabs: the GPU runs at full speed, but timers are throttled. Device work yields
  through `MessageChannel`, and load progress is sent from the data path.

## Wire protocols

**Page ↔ meeting point** (JSON over WebSocket `/meet?crew&dev&code&name&role&mem&owner`):

| from page | meaning |
|---|---|
| `candidate{score}` | I can host this well (0 = no) |
| `renew{epoch}` / `release{epoch}` | the host keeps / gives up the lease |
| `rtc{to,kind,sid,sdp,purpose}` | WebRTC offer/answer (purpose `host` = device link, `chat` = questions) |
| `status{ready,inFlight,work,served}` | the host: is the crew answering, how busy, the words each device helped write |
| `role{role,mem}` | a visitor pressed Contribute |

| from meeting point | meaning |
|---|---|
| `welcome{dev,host,code}` / `host{dev,epoch,why}` | who hosts now |
| `renewed{epoch,ttl_ms}` / `not_host` | lease kept / lost |
| `handover{to,drain_ms}` | finish up and release |
| `peer{dev,state,...}` | to the host: a page joined or left |
| `reload{why}` / `move{crew}` | newer code / rejoin another crew |

**Host ↔ device** (binary frames over a WebRTC data channel, the same frames the retired Python host
uses over WebSockets): `probe` (measure), `load{model,start,end}`, `forward` (activations
in, activations out), `ping`, `progress`.

**Chat link** (JSON over a WebRTC data channel): `ask{id,messages,max_tokens}` →
`queued{position}`*, `text{w}`*, `restart`, `done` | `error`.

## Trust today

Model files are checked byte for byte (SHA-256 per layer). Device math is spot-checked against
a reference (a near miss gets a recheck; a device that is far off, or misses 3 times, is
benched). Devices **do** see the activations of the questions they help answer. The meeting
point and directory see only who is connected and how much memory each offers.
