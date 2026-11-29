# Contributing

Thanks for wanting to help. This project runs a big AI model across ordinary people's
browsers. That has two consequences for every change:

1. **It runs on strangers' devices.** Nothing may install anything, read anything outside the
   page, or keep other people's conversations on a device.
2. **Devices come and go all the time.** Every change has to survive a device dropping, a
   tab going to the background, a host leaving, and a deploy happening mid-answer.

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) first (about 10 minutes). After that,
[docs/ROADMAP.md](docs/ROADMAP.md) shows what's open, and
[docs/DEVICE_RULES.md](docs/DEVICE_RULES.md) explains how devices join, get tested and leave.

## Setup

```bash
make setup                         # .venv with torch, transformers, safetensors, numpy
make model                         # the small test model (Qwen3-0.6B) into models/
cd meet && npm install             # Cloudflare's local runner (wrangler)
```

## Tests to run before a pull request

No graphics chip or real devices are needed. Every test below runs on one computer.

```bash
# once: the small test model's files (Qwen3-0.6B, cut one layer at a time, ~725 MB)
.venv/bin/python scripts/make_fixtures.py models/Qwen3-0.6B fixtures/qwen3-0.6b
# the test file server (serves those files the way the live site does)
node scripts/testserver.mjs &
# everything, one line per test (about 20 minutes)
scripts/run_all_tests.sh
# or one at a time, e.g.
node scripts/pagefleet_test.mjs http://127.0.0.1:8795 tests/fixtures/reference_0.6b.json
# after a deploy, the live site itself (a headless visitor asks Scout and the crew):
node scripts/live_check.mjs https://nodatacentersjustfriends.com all
```

## Rules for changes

- **Answers must not change.** The crew's output has to match the reference implementation
  word for word. A speed-up that changes answers is a bug.
- **Model files are checked byte for byte.** Never load weights without the SHA-256 check.
- **Test the failure, not just the success.** A new behaviour needs a test where a device
  drops, the host leaves, or the socket closes while it runs.
- **Plain words in the page.** Visitors aren't engineers: "the crew is busy: you are number 3
  in line", not "429 queue full".
- **Small pull requests.** One behaviour per pull request, with the test that proves it.
- **Write down why.** A non-obvious rule gets a one-line comment with its reason (and the
  date it was learned, if it came from a live incident).

## Decisions that aren't settled yet

Scaling across regions, how contribution credit turns into better access, and how to remove
the last central piece (the meeting point) are open. They're listed at the bottom of the
roadmap. Open an issue to discuss before building in those areas.

## License

Not chosen yet. Until a license is added, all rights are reserved by the author. Please
don't submit code you want to keep under a different license.
