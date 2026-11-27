# What the old host does that the new one doesn't (audit, 2026-11-27)

The main site still runs the **Python host** (one fixed machine, Butch's Mac). The direction is
the **page host** (the host role runs in whichever browser holds the lease). The page host
was ported for the core path (measure, plan, load, serve, re-plan, hand over) and then grew
new things (crews, directory, fair share, privacy). But several protections and jobs never
came along. The roadmap marked some of them done because the Python host has them. This
file is the honest list, and each line is a checklist item.

| Rule / feature | Python host | Page host | Why it matters | Plan |
|---|---|---|---|---|
| **Math checks** (spot-check device math, recheck near misses, bench liars) | ✅ (weak measure: see below) | ✅ 11-27 (`mathcheck_test`: a liar caught, banned, refused) | A stranger's device could return wrong numbers | Done, including checks shaped like real chain traffic: a device that cheats only inside the chain is caught and found by leaving devices out one at a time (`mathcheck_test`) |
| **Bans** for devices caught cheating | ✅ | ✅ 11-27 (kept by the meeting point: every later host refuses) | Same | Done |
| **Probation** (a device that dropped needs 10 min steady before carrying again) | ✅ | ✅ 11-27 (`parity_test`) | A flaky phone keeps breaking the chain | Done |
| **Helpers seed + check** (weak devices keep layer pieces for others, check math) (#180/#181) | ✅ | ✅ 11-27 (`parity_test`; helpers are preferred checkers) | Weak devices sit idle; every load comes from Hugging Face | Done |
| **Device tests remembered 12 h** (no re-test on every rejoin) | ✅ | ✅ 11-27 (the memory test stops at what the device already proved) | Rejoins are slower and riskier on phones | Done |
| **Learned memory limits on the host side** (strikes, shared lessons for identical devices) | ✅ | 🟡 device side only | Phones get offered loads that crashed them before | Port |
| **Standby seats** (spare devices ready to step in) | ✅ | 🟡 covered differently: helpers keep pieces, saved layers reload fast, the chain re-plans in seconds | A drop means a re-plan instead of a swap | Hot spares later if re-plans prove slow live |
| **Chain mode** (device to device, half the internet trips) | ✅ off by default | ✅ the only way, 11-27 (tests prove it ran) | Speed with 3+ devices; the base for private words with no extra trip | Done; private words through the chain next |
| **Output layer on the graphics chip** at the host | ✅ (Metal) | ✅ fixed 11-27 (was plain JS, ~0.5–1 s a word on the 30B) | Speed | Done, needs a live check |
| **Scout** (small model: instant simple answers) | ✅ | ❌ | Quick questions wait for the crew | Port after the security items |
| **Deep Brief, jobs board, follow-ups, web research, files** | ✅ | ❌ | The big-task features | Port (checklist §6) |
| **Device signatures / identify** | ✅ | ❌ | Better first guesses for unknown devices | Later |
| **Internet emulation for tests** (`wan_ms`) | ✅ | 🟡 test-only delays (words_local_test) | Honest speed numbers in tests | Fine for now |

## The old host's math check is weak
Its measure (cosine over all numbers) is decided by a few giant numbers the model always has: a
device scrambling a third of the rest scored 0.999 and passed. The page host also compares the
bulk. The old host should get the same fix (after logging what honest real GPUs score on it).

## How this stops happening again
- The page host replaces the Python host only when every ✅ in the Python column is ✅ in the
  page column, or deliberately dropped with a reason written here.
- The roadmap now says "Python host only" wherever that's the truth.
