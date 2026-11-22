"""Which device is this, and what should its spike test expect? (2026-11-21)

Apple hides the exact iPhone/iPad model from web pages, but a page still sees a
signature: screen size in points + pixel ratio, the GPU's reported limits and
features, a GPU timing score, the OS version in the user agent. `identify()`
matches that against Apple's published specs (IOS below) and narrows it to one
model or a short list, and says which when it can't tell.

Android phones and computers are NOT looked up: there are too many. They are
described only by what their browser reports (GPU name, cores, memory hint).

The answer is a starting point, never the limit: the spike test on the device
uses `prior_mb` as how far to test memory (an M4 iPad is tested up to M4-class
numbers, not phone numbers) and the layers it gets come from what it proves.

Signatures a person has confirmed ("this is my iPad Air M2") are stored in
~/.nodatacentersjustfriends/device_signatures.jsonl and win over the table next time.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

# Apple's published specs. (name, kind, css_w, css_h, dpr, chip, ram_gb, gpu_tier)
# css_w x css_h = the screen in points, portrait (what screen.width/height report).
# Display Zoom changes the points; such a phone matches nothing and is shown as
# "not in the table" until a person confirms it on the probe page.
# gpu_tier: rough relative GPU strength (A13 = 1.0), for telling apart models that
# share a screen; calibrated against real readings from the probe page.
IOS = [
    # iPhones (WebGPU needs iOS 26 = iPhone 11 / SE 2 and later; older ones use WebGL)
    ("iPhone 8", "iphone", 375, 667, 2, "A11", 2, 0.6),
    ("iPhone 8 Plus", "iphone", 414, 736, 3, "A11", 3, 0.6),
    ("iPhone SE (2nd gen)", "iphone", 375, 667, 2, "A13", 3, 1.0),
    ("iPhone SE (3rd gen)", "iphone", 375, 667, 2, "A15", 4, 1.6),
    ("iPhone X", "iphone", 375, 812, 3, "A11", 3, 0.6),
    ("iPhone XS", "iphone", 375, 812, 3, "A12", 4, 0.8),
    ("iPhone 11 Pro", "iphone", 375, 812, 3, "A13", 4, 1.0),
    ("iPhone XR", "iphone", 414, 896, 2, "A12", 3, 0.8),
    ("iPhone 11", "iphone", 414, 896, 2, "A13", 4, 1.0),
    ("iPhone XS Max", "iphone", 414, 896, 3, "A12", 4, 0.8),
    ("iPhone 11 Pro Max", "iphone", 414, 896, 3, "A13", 4, 1.0),
    # the minis draw at 375x812 points and scale down (Safari reports 375x812)
    ("iPhone 12 mini", "iphone", 375, 812, 3, "A14", 4, 1.2),
    ("iPhone 13 mini", "iphone", 375, 812, 3, "A15", 4, 1.6),
    ("iPhone 12", "iphone", 390, 844, 3, "A14", 4, 1.2),
    ("iPhone 12 Pro", "iphone", 390, 844, 3, "A14", 6, 1.2),
    ("iPhone 13", "iphone", 390, 844, 3, "A15", 4, 1.6),
    ("iPhone 13 Pro", "iphone", 390, 844, 3, "A15", 6, 2.0),
    ("iPhone 14", "iphone", 390, 844, 3, "A15", 6, 2.0),
    ("iPhone 16e", "iphone", 390, 844, 3, "A18", 8, 2.4),
    ("iPhone 12 Pro Max", "iphone", 428, 926, 3, "A14", 6, 1.2),
    ("iPhone 13 Pro Max", "iphone", 428, 926, 3, "A15", 6, 2.0),
    ("iPhone 14 Plus", "iphone", 428, 926, 3, "A15", 6, 2.0),
    ("iPhone 14 Pro", "iphone", 393, 852, 3, "A16", 6, 2.3),
    ("iPhone 15", "iphone", 393, 852, 3, "A16", 6, 2.3),
    ("iPhone 15 Pro", "iphone", 393, 852, 3, "A17 Pro", 8, 2.7),
    ("iPhone 16", "iphone", 393, 852, 3, "A18", 8, 2.9),
    ("iPhone 14 Pro Max", "iphone", 430, 932, 3, "A16", 6, 2.3),
    ("iPhone 15 Plus", "iphone", 430, 932, 3, "A16", 6, 2.3),
    ("iPhone 15 Pro Max", "iphone", 430, 932, 3, "A17 Pro", 8, 2.7),
    ("iPhone 16 Plus", "iphone", 430, 932, 3, "A18", 8, 2.9),
    ("iPhone 16 Pro", "iphone", 402, 874, 3, "A18 Pro", 8, 3.2),
    ("iPhone 17", "iphone", 402, 874, 3, "A19", 8, 3.4),
    ("iPhone 17 Pro", "iphone", 402, 874, 3, "A19 Pro", 12, 3.9),
    ("iPhone 16 Pro Max", "iphone", 440, 956, 3, "A18 Pro", 8, 3.2),
    ("iPhone 17 Pro Max", "iphone", 440, 956, 3, "A19 Pro", 12, 3.9),
    ("iPhone Air", "iphone", 420, 912, 3, "A19 Pro", 12, 3.6),
    # iPads (Safari on iPad reports a Mac user agent; touch points give it away)
    ("iPad (7th gen)", "ipad", 810, 1080, 2, "A10", 3, 0.5),
    ("iPad (8th gen)", "ipad", 810, 1080, 2, "A12", 3, 0.8),
    ("iPad (9th gen)", "ipad", 810, 1080, 2, "A13", 3, 1.0),
    ("iPad (10th gen)", "ipad", 820, 1180, 2, "A14", 4, 1.2),
    ("iPad (A16)", "ipad", 820, 1180, 2, "A16", 6, 2.3),
    ("iPad Air (4th gen)", "ipad", 820, 1180, 2, "A14", 4, 1.2),
    ("iPad Air (5th gen, M1)", "ipad", 820, 1180, 2, "M1", 8, 4.0),
    ("iPad Air 11-inch (M2)", "ipad", 820, 1180, 2, "M2", 8, 5.0),
    ("iPad Air 11-inch (M3)", "ipad", 820, 1180, 2, "M3", 8, 5.8),
    ("iPad Air (3rd gen)", "ipad", 834, 1112, 2, "A12", 3, 0.8),
    ("iPad Air 13-inch (M2)", "ipad", 1024, 1366, 2, "M2", 8, 5.0),
    ("iPad Air 13-inch (M3)", "ipad", 1024, 1366, 2, "M3", 8, 5.8),
    ("iPad mini (5th gen)", "ipad", 768, 1024, 2, "A12", 3, 0.8),
    ("iPad mini (6th gen)", "ipad", 744, 1133, 2, "A15", 4, 2.0),
    ("iPad mini (A17 Pro)", "ipad", 744, 1133, 2, "A17 Pro", 8, 2.7),
    ("iPad Pro 11-inch (1st gen)", "ipad", 834, 1194, 2, "A12X", 4, 1.6),
    ("iPad Pro 11-inch (2nd gen)", "ipad", 834, 1194, 2, "A12Z", 6, 1.7),
    ("iPad Pro 11-inch (3rd gen, M1)", "ipad", 834, 1194, 2, "M1", 8, 4.0),
    ("iPad Pro 11-inch (4th gen, M2)", "ipad", 834, 1194, 2, "M2", 8, 5.0),
    ("iPad Pro 12.9-inch (3rd gen)", "ipad", 1024, 1366, 2, "A12X", 4, 1.6),
    ("iPad Pro 12.9-inch (4th gen)", "ipad", 1024, 1366, 2, "A12Z", 6, 1.7),
    ("iPad Pro 12.9-inch (5th gen, M1)", "ipad", 1024, 1366, 2, "M1", 8, 4.0),
    ("iPad Pro 12.9-inch (6th gen, M2)", "ipad", 1024, 1366, 2, "M2", 8, 5.0),
    ("iPad Pro 11-inch (M4)", "ipad", 834, 1210, 2, "M4", 8, 7.0),
    ("iPad Pro 11-inch (M5)", "ipad", 834, 1210, 2, "M5", 12, 8.5),
    ("iPad Pro 13-inch (M4)", "ipad", 1032, 1376, 2, "M4", 8, 7.0),
    ("iPad Pro 13-inch (M5)", "ipad", 1032, 1376, 2, "M5", 12, 8.5),
]

# Where an iPhone/iPad STARTS, not a cap (Butch 11-21: newer phones and M-chip
# iPads are the pool's best assets; proceed cautiously, don't limit them).
# Safari gives no out-of-memory warning: it just kills the tab. So a device starts
# at a cautious share of its RAM and climbs from there as loads come out clean
# (mesh/fleet.py DeviceLimits.cap); one crash puts it one layer below the layer
# that killed it, and every device of the same model learns from it.
# The only real data point: 4 GB iPhones load 386 MB and are killed at 579 MB
# (~14% of RAM, 11-16/17). Bigger-RAM and M-chip starts are cautious guesses
# that the fleet corrects upward.
IOS_START_SHARE = (                  # (min RAM GB, M chip?) -> share; first match wins
    ((8, True), 0.30),               # M1-M5 iPads
    ((8, False), 0.22),              # A17 Pro / A18 / A19 phones, iPad mini A17 Pro
    ((6, False), 0.18),              # 6 GB phones/iPads (12 Pro..16 era)
    ((0, False), 0.15),              # 3-4 GB: just under the measured kill point
)
OTHER_TEST_SHARE = 0.30
DEFAULT_TEST_MB = 2048           # a computer that reports no memory: test this far
DEFAULT_IOS_TEST_MB = 512        # an iPhone/iPad we could not identify
MAX_TEST_MB = 8192               # never test past this, on anything
MAX_OTHER_TEST_MB = 4096         # computers/Android: proving 4 GB covers any slice we hand out
# Big graphics cards (11-21, Butch's RTX A4500 tested only 4 GB of its 20): a card
# the browser names has a fixed memory size, so the test may start much higher.
# 80% of the card's memory, at most 16 GB; the rest is the desktop, the browser
# and other apps (the test still proves it step by step before anything loads). (GB; where a name ships in two sizes, the smaller one.)
DISCRETE_SHARE = 0.80
MAX_DISCRETE_TEST_MB = 16384
DISCRETE_VRAM = (
    (r"RTX A6000|RTX 6000 Ada", 48), (r"RTX A5500", 24), (r"RTX A5000|RTX 5000 Ada", 24),
    (r"RTX A4500|RTX 4500 Ada", 20), (r"RTX A4000|RTX 4000 Ada", 16), (r"RTX A2000", 6),
    (r"RTX 5090", 32), (r"RTX 5080|RTX 5070 Ti|RTX 5060 Ti", 16), (r"RTX 5070", 12),
    (r"RTX 4090|RTX 3090", 24), (r"RTX 4080", 16), (r"RTX 4070 Ti SUPER", 16),
    (r"RTX 4070|RTX 3080 Ti", 12), (r"RTX 3080", 10), (r"RTX 4060 Ti|RTX 3070|RTX 3060 Ti|RTX 2080", 8),
    (r"RTX 3060", 8), (r"RTX 4060", 8), (r"Quadro RTX 8000", 48), (r"Quadro RTX 6000", 24),
    (r"Quadro RTX 5000", 16), (r"Quadro RTX 4000", 8),
    (r"Radeon RX 7900 XTX", 24), (r"Radeon RX 7900", 20), (r"Radeon RX 6900|Radeon RX 6800|Radeon RX 7800", 16),
    (r"Radeon RX 7700|Radeon RX 6700", 10), (r"Radeon PRO W7900", 48), (r"Radeon PRO W7800", 32),
)


def discrete_vram_gb(gpu_name: str):
    for pat, gb in DISCRETE_VRAM:
        if re.search(pat, gpu_name or "", re.I):
            return gb
    return None

CONFIRMED = Path(os.environ.get("NODATACENTERSJUSTFRIENDS_SIGNATURES")
                 or Path.home() / ".nodatacentersjustfriends" / "device_signatures.jsonl")


def _num(v, d=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def platform_of(sig: dict) -> str:
    ua = str(sig.get("ua", ""))
    touch = _num(sig.get("touch"))
    if "iPad" in ua or ("Macintosh" in ua and touch > 1):
        return "ipad"
    if "iPhone" in ua:
        return "iphone"
    if "Android" in ua:
        return "android-tablet" if "Mobile" not in ua else "android"
    if "Macintosh" in ua:
        return "mac"
    if "Windows" in ua:
        return "windows"
    if "CrOS" in ua:
        return "chromebook"
    if "Linux" in ua:
        return "linux"
    return "device"


def signature_key(sig: dict) -> str:
    """What makes two devices look the same to us (for confirmed matches)."""
    g = sig.get("gpu") or {}
    lim = g.get("limits") or {}
    parts = [platform_of(sig), f"{int(_num(sig.get('w')))}x{int(_num(sig.get('h')))}@{_num(sig.get('dpr')):g}",
             str(g.get("vendor", "")), str(g.get("architecture", "")), str(g.get("device", "")),
             ",".join(sorted(g.get("features") or [])),
             str(lim.get("maxBufferSize", "")), str(lim.get("maxComputeWorkgroupStorageSize", "")),
             str(sig.get("webgl_renderer", ""))]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def _confirmed() -> dict:
    out = {}
    try:
        for line in CONFIRMED.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("model") and row.get("key"):
                out[row["key"]] = row["model"]
    except OSError:
        pass
    return out


def confirm(sig: dict, model: str) -> dict:
    """A person says what this device is: remember it for this signature."""
    row = {"key": signature_key(sig), "model": str(model)[:80], "sig": sig}
    CONFIRMED.parent.mkdir(parents=True, exist_ok=True)
    with CONFIRMED.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def _runs_26(m: tuple) -> bool:
    """iOS/iPadOS 26 (the first with WebGPU in Safari): iPhone 11 / SE 2 and
    later (A13+), iPads with A12 and later."""
    chip = m[5]
    if chip in ("A10", "A11"):
        return False
    return not (m[1] == "iphone" and chip == "A12")


def _ios_candidates(sig: dict, plat: str) -> list[tuple]:
    w, h = sorted((_num(sig.get("w")), _num(sig.get("h"))))
    dpr = round(_num(sig.get("dpr"), 1))
    out = [m for m in IOS if m[1] == plat and (m[2], m[3]) == (w, h) and m[4] == dpr]
    if (sig.get("gpu") or {}).get("webgpu"):     # WebGPU present => iOS 26 or later
        out = [m for m in out if _runs_26(m)] or out
    return out


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def reported_gpu(sig: dict) -> str:
    """The graphics chip's name as the browser reports it, cleaned up. Chrome's
    WebGL renderer usually names it ("ANGLE (Apple, ANGLE Metal Renderer: Apple M3,
    ...)" -> "Apple M3"); Safari only says "Apple GPU"."""
    r = str(sig.get("webgl_renderer") or "")
    m = re.match(r"ANGLE \(([^,]*), (.*?)(?:,|\)$)", r)
    if m:
        name = m.group(2)
        name = re.sub(r"^ANGLE \w+ Renderer: ", "", name)
        name = re.sub(r"\s+(Direct3D|D3D|vs_|ps_|OpenGL|Vulkan).*$", "", name).strip()
        if name and name.lower() not in ("apple gpu", "unspecified"):
            return name
    elif r and r.lower() not in ("apple gpu", "webkit webgl"):
        return r[:60]
    g = sig.get("gpu") or {}
    return str(g.get("description") or " ".join(x for x in (g.get("vendor"), g.get("architecture")) if x))[:60]


def _describe_other(sig: dict, plat: str) -> str:
    words = {"android": "Android phone", "android-tablet": "Android tablet", "mac": "Mac",
             "windows": "Windows computer", "chromebook": "Chromebook", "linux": "Linux computer"}
    out = [words.get(plat, "Device")]
    gpu = reported_gpu(sig)
    if gpu:
        out.append(gpu)
    return " · ".join(out)


def identify(sig: dict) -> dict:
    """{label, platform, candidates, chip, ram_gb, confidence, prior_mb, how, key}."""
    out = _identify(sig)
    out["key"] = signature_key(sig)
    if out.get("platform") not in ("iphone", "ipad"):
        vram = discrete_vram_gb(reported_gpu(sig))
        if vram:
            out["vram_gb"] = vram
            out["prior_mb"] = max(out.get("prior_mb") or 0, int(min(MAX_DISCRETE_TEST_MB, vram * 1024 * DISCRETE_SHARE)))
            out.setdefault("facts", []).append(f"graphics card with {vram} GB of its own memory")
    return out


def _identify(sig: dict) -> dict:
    plat = platform_of(sig)
    facts = []
    cores = int(_num(sig.get("cores")))
    mem = _num(sig.get("memory_gb"))
    if cores:
        facts.append(f"{cores} cores")
    if mem:   # the browser's own figure: rounded down, and capped, so "at least"
        facts.append(f"at least {mem:g} GB memory (browser's figure)")
    known = _confirmed().get(signature_key(sig))
    if known:
        row = next((m for m in IOS if m[0] == known), None)
        ram = row[6] if row else (mem or None)
        return {"label": known, "platform": plat, "candidates": [known], "chip": row[5] if row else None,
                "ram_gb": ram, "confidence": "confirmed", "facts": facts,
                "prior_mb": _prior(plat, ram, row[5] if row else None), "how": "a person confirmed this signature"}
    if plat in ("iphone", "ipad"):
        cands = _ios_candidates(sig, plat)
        score = _num(sig.get("gpu_score"))
        how = f"screen {int(_num(sig.get('w')))}x{int(_num(sig.get('h')))} @{_num(sig.get('dpr')):g}x"
        per_tier = _score_per_tier()
        if len(cands) > 1 and score > 0 and per_tier:
            # with a calibrated score, keep the candidates whose GPU tier fits
            tier = score / per_tier
            fit = [m for m in cands if 0.75 * m[7] <= tier <= 1.33 * m[7]]
            if fit:
                cands, how = fit, how + " + GPU timing"
        if not cands:
            word = "iPhone" if plat == "iphone" else "iPad"
            return {"label": f"{word} (model not in the table)", "platform": plat, "candidates": [],
                    "chip": None, "ram_gb": None, "confidence": "unknown", "facts": facts,
                    "prior_mb": _prior(plat, None), "how": how + ": no match"}
        names = [m[0] for m in cands]
        chips = sorted({m[5] for m in cands}, key=lambda c: [m[5] for m in cands].index(c))
        rams = [m[6] for m in cands]
        return {"label": _join(names), "platform": plat, "candidates": names,
                "chip": _join(chips), "ram_gb": min(rams),
                "confidence": "exact" if len(names) == 1 else "narrowed",
                "facts": facts, "prior_mb": _prior(plat, min(rams), min(chips, key=_chip_rank)), "how": how}
    return {"label": _describe_other(sig, plat), "platform": plat, "candidates": [], "chip": None,
            "ram_gb": mem or None, "confidence": "reported", "facts": facts,
            "prior_mb": _prior(plat, mem or None), "how": "what the browser reports"}


def _chip_rank(chip: str) -> int:
    return 1 if str(chip).startswith("M") else 0


def _prior(plat: str, ram_gb, chip=None) -> int:
    """Where the spike test starts (MB). Uses the lowest RAM and weakest chip among
    the candidates, so a narrowed guess never over-tests the smaller model. This is
    a starting point: the fleet raises a device past it once its loads prove clean."""
    ios = plat in ("iphone", "ipad")
    if not ram_gb:
        return DEFAULT_IOS_TEST_MB if ios else DEFAULT_TEST_MB
    if ios:
        m_chip = str(chip or "").startswith("M")
        share = next(sh for (gb, needs_m), sh in IOS_START_SHARE
                     if ram_gb >= gb and (m_chip or not needs_m))
    else:
        share = OTHER_TEST_SHARE
    return int(min(MAX_TEST_MB if ios else MAX_OTHER_TEST_MB, ram_gb * 1024 * share))


def _score_per_tier() -> float | None:
    """GPU timing score per tier unit, from devices a person confirmed (the
    score depends on our test kernel, so it is calibrated, never assumed)."""
    tiers = {m[0]: m[7] for m in IOS}
    vals = []
    try:
        for line in CONFIRMED.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            sc = _num((row.get("sig") or {}).get("gpu_score"))
            if sc > 0 and row.get("model") in tiers:
                vals.append(sc / tiers[row["model"]])
    except OSError:
        return None
    if len(vals) < 2:
        return None
    vals.sort()
    return vals[len(vals) // 2]


def kind_key(kind: str | None, ident: dict | None) -> str | None:
    """Devices that share crash lessons: same engine kind AND same identified
    model (an iPhone 11's crash must not cap an M4 iPad)."""
    if not kind:
        return None
    if ident and ident.get("confidence") in ("exact", "confirmed") and ident.get("label"):
        return f"{kind}|{ident['label']}"
    if ident and ident.get("chip") and ident.get("confidence") == "narrowed":
        return f"{kind}|{ident['chip']}|{ident.get('ram_gb')}"
    return f"{kind}|{(ident or {}).get('platform', '?')}|{(ident or {}).get('label', '')}"


_SAFE = re.compile(r"[^\w .,()+/'-]")


def clean_label(s: str) -> str:
    return _SAFE.sub("", str(s))[:60].strip()
