"""The host checks its own memory before it loads anything (Butch 11-21: "lets get
better at spike testing stuff to find limits before loading entire things and
crashing").

Devices prove their memory before a layer downloads; the Mac host used to plan
on a flat 72% of its RAM and cut layers for devices in parallel, and twice on
11-21 the watchdog (scripts/go_online.sh: stop the host under 30% free) had to
stop it. Here the host measures, the same way the watchdog does:

    headroom_bytes()   memory it may still use before the watchdog line, minus
                       a safety margin
    wait_for(nbytes)   before a big allocation (cutting a layer for a device):
                       wait until there is room, or give up with an error the
                       device sees, instead of pushing the Mac over the line
"""
from __future__ import annotations

import os
import re
import subprocess
import time

WATCHDOG_FREE = float(os.environ.get("NODATACENTERSJUSTFRIENDS_WATCHDOG_FREE", "30")) / 100   # go_online.sh's line
MARGIN = 0.06                      # stay this far above the line (spikes the sampler misses)


def total_bytes() -> int:
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                  text=True, timeout=5).stdout.strip())
    except Exception:  # noqa: BLE001
        return 16 * 1024 ** 3


def free_fraction() -> float | None:
    """macOS 'System-wide memory free percentage' (what the watchdog reads)."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"free percentage:\s*(\d+)%", out)
        return int(m.group(1)) / 100 if m else None
    except Exception:  # noqa: BLE001
        return None


def headroom_bytes() -> int | None:
    """Bytes the host can still take before it nears the watchdog line (None:
    unknown, e.g. not macOS; callers then fall back to their old rule)."""
    f = free_fraction()
    if f is None:
        return None
    return max(0, int((f - WATCHDOG_FREE - MARGIN) * total_bytes()))


class NoRoom(RuntimeError):
    pass


def wait_for(nbytes: int, what: str, timeout: float = 90.0, log=None) -> None:
    """Block until `nbytes` fit under the line, or raise NoRoom after `timeout`."""
    t0, said = time.time(), False
    while True:
        room = headroom_bytes()
        if room is None or room >= nbytes:
            return
        if not said and log:
            log({"event": "memory_wait", "what": what, "need_mb": nbytes // 2 ** 20, "room_mb": room // 2 ** 20})
            said = True
        if time.time() - t0 > timeout:
            raise NoRoom(f"the host is short of memory for {what} "
                         f"(needs {nbytes // 2 ** 20} MB, has {room // 2 ** 20} MB above its safety line)")
        time.sleep(2.0)
