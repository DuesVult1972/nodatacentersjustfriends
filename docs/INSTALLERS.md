# Installers — what is one-click today, and what is not

## The short version

| device | status | how |
|---|---|---|
| MacBook (coordinator + worker) | **one-click, tested** | double-click `install/Mac-Install.command`, then `install/Mac-Start.command` |
| friend's Windows PC (worker) | **one-click, generated** (not run on Windows hardware here) | double-click `install/Windows-Install.bat`, then `Start-Worker.bat` |
| iPhone / iPad / wife's iPhone | **blocked — needs Xcode + signing** | `scripts/ios-preflight.sh` says exactly what is missing |

The iPhone/iPad worker code is written and *is* the same code that runs on this
Mac's GPU; only the build and signing step is missing, and it cannot be done from
this machine.

## What the Mac installer does

1. Finds Python 3.10+ (prefers 3.11–3.13), creates `.venv` inside the repo.
2. Installs `torch`, `transformers`, `safetensors`, `numpy` into it. No sudo, no
   system change.
3. Downloads Qwen3-0.6B (~1.5 GB) into `models/`.
4. Builds the native Swift + Metal worker if `swiftc` exists (optional).
5. Writes `nodes.json` for a single machine.

Everything lives in the repo folder. To uninstall: delete the folder.

Then `install/Mac-Start.command` starts the coordinator and opens
`http://127.0.0.1:8765` — a chat window that streams tokens.

**Gatekeeper note:** a `.command` file downloaded from the internet is quarantined.
First run: right-click → Open, or `xattr -d com.apple.quarantine install/*.command`.

## What the Windows installer does

Double-click `install/Windows-Install.bat`. It creates `.venv`, installs the **CUDA**
torch wheel (falls back to CPU if the index is unreachable), downloads the model,
generates a 32-character token, and writes:

* `Start-Worker.bat` — double-click to start serving; it contains the token and the
  layer range.
* `node-snippet.json` — send this file to whoever runs the Mac; it is the entry to
  paste into `nodes.json`, with the token already filled in.

Replace `<this PC's Tailscale IP>` in the snippet with the output of
`tailscale ip -4`. The installer is generated from the same `install/install.py`
that runs on macOS, so the venv/deps/model logic is the tested one; the `.bat`
launch path itself has not been executed on Windows in this environment — treat it
as unverified.

## What the iPhones and iPad need

`scripts/ios-preflight.sh` on this machine reports:

```
[MISS] full Xcode (xcodebuild)
[MISS] iphoneos SDK
[MISS] connected, trusted iOS device
[MISS] Apple Development signing identity
[warn] free disk: 12 GB — Xcode needs ~20 GB, builds need ~10 GB more
```

To unblock, in order:

1. Free ~40 GB of disk (the build machine, not the phone).
2. Install Xcode from the App Store (~15–20 GB), open it once, accept the licence.
3. `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`
4. Xcode → Settings → Accounts → add your Apple ID.
5. Connect each device by cable, unlock, Trust, enable Developer Mode.
6. `brew install xcodegen`
7. `./swift/build-and-install-ios.command` (prompts for Team ID + device UDID).

Apple's terms matter more than the tooling:

* **Free Apple ID:** the app must be reinstalled every **7 days**, and each device
  must be plugged into this Mac to install. Fine for a weekend test, not for a
  device your wife actually uses.
* **Paid Developer Program ($99/yr):** one year per signing, up to 100 devices, and
  TestFlight so a phone can install without a cable. This is the realistic path for
  "install it on my wife's iPhone".

The app also needs the model files copied into its Documents folder
(Finder → device → Files → Mesh Worker); bundling 1.5 GB inside the app is possible
but slow to install.

## Sending the link to a phone

```bash
python -m mesh.cli web --host 0.0.0.0 --port 8765 --tls   # HTTPS: required for WebGPU
python -m mesh.cli link --airdrop                          # URL + Desktop .webloc
```

`--tls` matters: browsers only expose WebGPU in a secure context, so plain
`http://192.168.x.x` gives "WebGPU is not available in this browser" on a device
that supports it perfectly well. Accept the certificate warning once per device.
If a phone seems stuck, remember the first request downloads a shard: the page now
streams it with a live MB counter, and defaults to **4 layers (63 MB)** rather than
28 (442 MB), because a tab can be killed for memory before 442 MB arrives. Run the
full model with `?start=0&end=28` once 4 layers work.

If a device cannot load the HTTPS page at all, open `http://<ip>:8766/diag` — a
plain-HTTP, read-only listener that proves the network path works before the
certificate is accepted. If that loads and https does not, the device is rejecting
the self-signed certificate; if neither loads, the device is on another network
(guest Wi-Fi, cellular, or AP isolation).

If a device still fails, open `/diag` on it — that page reports the secure-context
flag, whether `navigator.gpu` exists, the OS version and whether the server is
reachable, and prints the specific fix.

`--host 127.0.0.1` (the default) is unreachable from a phone. `link` refuses to
claim success unless the port is actually open on that address, and it writes
`~/Desktop/Nodatacentersjustfriends.webloc`, which AirDrop hands to an iPhone or iPad as a link.
The page it points at is the 28-layer GPU self-test, so opening the link measures
the device.

The web UI has no password: keep it on your own network.

## What will actually fit on four devices

Today only the MacBook can compute, so the real capacity is ~12 GB:

| config | fits | projected |
|---|---|---|
| Mac alone, Qwen3-4B bf16 | 7.3 GB | ~16 tok/s |
| Mac alone, Qwen3-8B bf16 | 13.9 GB | **no** — needs the PCs |

With the iOS app built, a realistic four-device budget (Mac 12 GB + iPad 6 GB +
iPhone 4 GB + iPhone 4 GB ≈ 26 GB) allows:

| model | bf16 | int8 | verdict |
|---|---|---|---|
| Qwen3-8B | 16 GB | 8 GB | fits bf16 |
| Qwen3-14B | 28 GB | 14 GB | fits int8 only |
| Qwen3-32B | 62 GB | 31 GB | no |

So the first genuinely interesting four-device target is **8B in bf16**, or 14B once
int8 is wired through the mobile worker (int8 exists in the Swift worker, measured at
~2 % activation error, diverging from fp32 after ~33 greedy tokens). iPhones also
need to stay in the foreground: iOS suspends background apps, so a phone in a pocket
is not a worker.

## Test order once the app builds

1. Mac + iPad, 0.6B, 8–12 tokens — proves the phone executes layers.
2. Add the iPhone as a third stage; confirm each device's layer count rises in the
   trace (`evidence/*.json`).
3. Move to 8B bf16 with the Mac holding the majority of layers.
4. Kill the phone's app mid-generation; the session must fail loudly, not return
   wrong text.
