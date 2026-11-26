"""Seeding: devices that carry no layers keep layer pieces for the others (Decision #180).

A friend's device can be too small or slow to carry layers and still have storage
and an upload link. The host's own upload is the scarce thing (about 16 Mbps at
home; the 235B is ~124 GB), so every layer piece it uploads should be uploaded
once, then handed from device to device:

- helpers keep pieces in storage (not memory), assigned here by free space;
- a loading device is told which helpers hold each of its layers, opens a WebRTC
  link to one (the host only relays the offer and the answer), and checks every
  piece by SHA-256 as usual; any trouble falls back to the host's own download;
- a helper that keeps a range is also the natural one to check that range's math
  (it already holds the pieces: mesh/fleet.py `_helper_for_check`).

Pieces are per layer (devices already download and save one layer at a time), so
a new plan with different ranges still reuses every piece.
"""
from __future__ import annotations

import os
import re

COPIES = int(os.environ.get("NODATACENTERSJUSTFRIENDS_SEED_COPIES", "2"))
# STUN finds a device's public address so two homes can connect directly. It sees
# addresses only, never layers or prompts. Cloudflare's, since the tunnel is theirs
# already. NODATACENTERSJUSTFRIENDS_ICE="" turns it off (the simulator: one machine).
_ICE = os.environ.get("NODATACENTERSJUSTFRIENDS_ICE", "stun:stun.cloudflare.com:3478")
ICE = [{"urls": u} for u in _ICE.split(",") if u]
UNKNOWN_STORAGE_MB = 2000.0      # a device that doesn't say (no storage estimate)


def piece(model_id: str, layer: int) -> str:
    """How a device names a saved layer piece (its `have` list)."""
    return f"{model_id}:{layer}-{layer + 1}"


def assign(layers: list[int], helpers: dict[str, dict], layer_mb: float,
           copies: int = COPIES) -> dict[str, list[int]]:
    """New pieces for helpers to keep, so every layer has `copies` holders.

    helpers: name -> {"have": set of layers held, "free_mb": storage left}. Each
    missing copy goes to the helper with the most room that doesn't hold it yet;
    a helper's job is its layers in order. Nothing is assigned past a helper's room.
    A layer nobody holds gets ONE copy per round: that copy is the only one the
    host uploads, and the next copies are made from it, helper to helper.
    """
    free = {n: float(h.get("free_mb") or 0.0) for n, h in helpers.items()}
    have = {n: set(h.get("have") or ()) for n, h in helpers.items()}
    jobs: dict[str, list[int]] = {}
    for layer in layers:
        holders = sum(1 for n in have if layer in have[n])
        for _ in range(min(1, copies) if holders == 0 else max(0, copies - holders)):
            room = [n for n in helpers if layer not in have[n] and free[n] >= layer_mb]
            if not room:
                break
            pick = max(room, key=lambda n: (free[n], n))
            free[pick] -= layer_mb
            have[pick].add(layer)
            jobs.setdefault(pick, []).append(layer)
    return {n: sorted(v) for n, v in jobs.items()}


def holders(layers, devices: dict[str, set], model_id: str) -> dict[str, list[str]]:
    """layer -> names of devices holding its piece (keys are strings: JSON)."""
    out = {}
    for layer in layers:
        names = sorted(n for n, have in devices.items() if piece(model_id, layer) in have)
        if names:
            out[str(layer)] = names
    return out


def held(have, model_id: str) -> list[int]:
    """The single-layer pieces of this model in a device's `have` list."""
    pat = re.compile(rf"^{re.escape(model_id)}:(\d+)-(\d+)$")
    out = []
    for h in have:
        m = pat.match(h)
        if m and int(m.group(2)) - int(m.group(1)) == 1:
            out.append(int(m.group(1)))
    return sorted(out)
