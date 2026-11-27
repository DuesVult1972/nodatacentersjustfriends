# Removing the central meeting point (approved 2026-11-27, Decision #185)

Today one Cloudflare service does four jobs: it hands out the page, lets two browsers find
each other (WebRTC needs a go-between for the first hello), picks each crew's host (the
lease), and runs the directory. If it goes down, no new device can join and no host can
change. The aim is a network that keeps running with **no service anyone has to run**.

Browsers can't accept incoming connections, so the first hello always needs some public
go-between. The fix is to make that go-between **many independent ones, run by strangers,
interchangeable**, and to need it only for the first hello.

## Phase 1: the crew outlives the meeting point ✅ (verified 11-27, `scripts/outage_test.mjs`)
- Meeting point down for 60 s (four leases): visitors kept getting the same answers over the
  crew's own links, nobody changed roles, and when it came back the same host took the lease
  again with no re-plan.
- Still needs the meeting point: a brand-new device joining, or a dropped one coming back,
  during the outage. Both need a go-between to say hello, which is phase 2.
- Devices and the host already talk over direct WebRTC links. When the meeting point drops,
  the host keeps answering and keeps its devices (the lease grace from 11-27 already covers
  a short outage).
- New: while the meeting point is unreachable, the host's own links carry everything it
  needs. Devices hand WebRTC offers for newcomers along the existing links (a device
  introduces a friend), and the host keeps the crew's roster itself.
- Test: kill the local meeting point mid-answer; the answer finishes, the next question is
  answered, and a device that drops and comes back relinks through a crew-mate.

## Phase 2: many go-betweens instead of one
- First hellos go through public relays that already exist and that many people run
  (Nostr relays, WebTorrent trackers). A page tries several; any one is enough. This is how
  serverless WebRTC libraries such as Trystero work.
- The Cloudflare meeting point stays as one go-between among several, no longer required.
- Messages on public relays are signed by the crew and encrypted, so a relay sees noise.

## Phase 3: hosts are chosen by the crew, not by a service
- Every device in a crew sees the same scores (gossiped over the links). The host is the
  best score, ties broken by device id; a change needs the same 25% for 3 minutes as today.
- Epochs come from the crew: the new host announces epoch+1, signed; devices follow the
  highest epoch they see from a device that out-scores the last host.
- The directory becomes gossip too: each host announces its crew's memory, speed pool and
  load on the relays, and a joining device picks a crew from what it hears.

## What stays central, and why
- **The page itself.** Someone has to serve the code. It can be mirrored anywhere (GitHub
  Pages, IPFS, any static host), and every copy works the same, because nothing in the page
  depends on one server.
- **Model files** already come from Hugging Face's public copy, and devices seed each other.

## Order of work
Phase 1 first. It's small, it makes today's network survive a Cloudflare outage, and it
can be tested locally. Phase 2 needs a choice of public relays (privacy: relays see that a
device is online, not what it says). Phase 3 is the big one and needs the simulator with
20+ devices and real internet delay before it touches anyone's device.
