# What the old host does that the new one doesn't (audit, 2026-11-27)

The main site still runs the **Python host** (one fixed machine, Butch's Mac). The direction is
the **page host** (the host role runs in whichever browser holds the lease). The page host
was ported for the core path (measure, plan, load, serve, re-plan, hand over) and then grew
new things (crews, directory, fair share, privacy). But several protections and jobs never
came along. The roadmap marked some of them done because the Python host has them. This
file is the honest list, and each line is a checklist item.

| Rule / feature | Python host | Page host | Why it matters | Plan |
|---|---|---|---|---|
| **Math checks** (spot-check device math, recheck near misses, bench liars) | ✅ | ❌ | A stranger's device could return garbage or tamper with answers; nothing would catch it | **Port next** (security) |
| **Bans** for devices caught cheating | ✅ | ❌ | Same | With math checks |
| **Probation** (a device that dropped needs 10 min steady before carrying again) | ✅ | ❌ | A flaky phone keeps breaking the chain | Port |
| **Helpers seed + check** (weak devices keep layer pieces for others, check math) (#180/#181) | ✅ | ❌ | Weak devices sit idle; every load comes from Hugging Face | Port |
| **Device tests remembered 12 h** (no re-test on every rejoin) | ✅ | ❌ | Rejoins are slower and riskier on phones | Port |
| **Learned memory limits on the host side** (strikes, shared lessons for identical devices) | ✅ | 🟡 device side only | Phones get offered loads that crashed them before | Port |
| **Standby seats** (spare devices ready to step in) | ✅ | ❌ | A drop means a full re-plan instead of a swap | Port |
| **Chain mode** (device to device, half the internet trips) | ✅ off by default | ✅ the only way, 11-27 (tests prove it ran) | Speed with 3+ devices; the base for private words with no extra trip | Done; private words through the chain next |
| **Output layer on the graphics chip** at the host | ✅ (Metal) | ✅ fixed 11-27 (was plain JS, ~0.5–1 s a word on the 30B) | Speed | Done, needs a live check |
| **Scout** (small model: instant simple answers) | ✅ | ❌ | Quick questions wait for the crew | Port after the security items |
| **Deep Brief, jobs board, follow-ups, web research, files** | ✅ | ❌ | The big-task features | Port (checklist §6) |
| **Device signatures / identify** | ✅ | ❌ | Better first guesses for unknown devices | Later |
| **Internet emulation for tests** (`wan_ms`) | ✅ | 🟡 test-only delays (words_local_test) | Honest speed numbers in tests | Fine for now |

## How this stops happening again
- The page host replaces the Python host only when every ✅ in the Python column is ✅ in the
  page column, or deliberately dropped with a reason written here.
- The roadmap now says "Python host only" wherever that's the truth.
