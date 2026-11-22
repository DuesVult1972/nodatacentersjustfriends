# iOS / iPadOS build — exact state and steps

**Status: never compiled, never signed, never run on a device.** This Mac has
only the Command Line Tools (`/Library/Developer/CommandLineTools`); there is no
`Xcode.app`, no `iphoneos` SDK, and no connected iPhone or iPad. Everything below
that *could* be validated here was:

| step | state |
|---|---|
| shared worker sources compile (macOS, `swiftc`, CLT only) | done, runs against real Qwen3 weights |
| `swift/ios/MeshWorkerApp.swift` parses | done (`swiftc -parse`) |
| `project.yml` → `MeshWorker.xcodeproj` | done (`xcodegen` 2.46.0) |
| iOS app type-check / link / sign | **blocked — no iOS SDK** |
| install on device | **blocked — no Xcode, no device** |

## What to run on a machine with Xcode

```bash
# 1. Full Xcode, selected, first-run completed (licence accepted)
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
xcodebuild -version

# 2. Apple ID signed into Xcode > Settings > Accounts, device plugged in,
#    unlocked, trusted, Developer Mode on.
brew install xcodegen
cd swift && ./build-and-install-ios.command      # prompts for Team ID + device UDID
```

The script runs `xcodegen generate`, then

```bash
xcodebuild -project MeshWorker.xcodeproj -scheme MeshWorker -configuration Release \
  -destination "id=<UDID>" -derivedDataPath build \
  DEVELOPMENT_TEAM=<TEAM_ID> CODE_SIGN_STYLE=Automatic -allowProvisioningUpdates build
xcrun devicectl device install app --device <UDID> build/Build/Products/Release-iphoneos/MeshWorker.app
```

Expected first-build errors, and what they mean:

* `Signing for "MeshWorker" requires a development team` → Team ID or Apple ID
  missing, or the bundle id `dev.nodatacentersjustfriends.worker` is already registered to
  another account (change it in `project.yml`).
* `Unable to install ... application-identifier entitlement` → the device is in
  a different team, or Developer Mode is off.
* `'MetalPerformanceShaders' is unavailable` → deployment target below iOS 17;
  raise `IPHONEOS_DEPLOYMENT_TARGET`.

## Getting the model onto the phone

The app looks for `Documents/Qwen3-0.6B/{config.json,model.safetensors}` and the
Info.plist enables file sharing, so:

1. `open ~/Nodatacentersjustfriends/models/Qwen3-0.6B` and copy the folder to the device through
   Finder → device → Files → Mesh Worker.
2. Open the app: it reports `13..<21 resident` once the weights are uploaded to
   the GPU.
3. Enter the worker token and the layer range the coordinator assigned, tap
   Start. The app listens on port 9200.

## Realistic expectations on a phone

* **fp32 does not fit comfortably.** Each Qwen3-0.6B block is ~62 MB of fp32
  weights; 8 blocks is ~500 MB plus a KV cache that grows to ~8 MB per session
  per layer at 256 positions. An iPhone with 8 GB can hold 4–6 blocks; expect
  Metal allocation failures above that.
* **int8 is the path that fits.** `--quantize int8` cuts the same 8 blocks to
  ~125 MB and is ~2× faster on the M3 (measured: 3.1 ms vs 10.0 ms for 8 layers).
  It is *not* token-identical to fp32 beyond roughly 30 generated tokens, so a
  phone using int8 should not be mixed with fp32 peers in a session where parity
  matters — the coordinator's replica verification will flag the mismatch if you
  enable `--verify-every`.
* **Thermals.** Sustained decode on a fanless phone will throttle. The worker
  has no thermal governor yet; the app dims the screen and holds the idle timer,
  which is necessary but not sufficient.
* **Foreground only.** iOS suspends the process when the app leaves the
  foreground; `isIdleTimerDisabled` does not survive backgrounding and there is
  no background GPU entitlement being claimed.

## Coordinator wiring (no discovery yet)

```json
{"name": "iphone", "host": "192.168.1.42", "port": 9200,
 "token": "<the token typed into the app>", "layers": [13, 21]}
```

`mesh/cli.py` currently builds plans in code; a `--nodes file.json` loader is the
first thing to add before this is usable by a non-developer. The iPhone must be
the *last* stage or an intermediate one — either works; the coordinator holds no
layer state.

## What is verified today instead

The same Swift worker binary, same sources minus the SwiftUI file, runs on this
Mac's GPU and participates in a real three-stage pipeline with token-identical
output to `transformers` (`evidence/verify-native.json`). The iOS-specific code
is the ~140 lines in `MeshWorkerApp.swift` plus the Info.plist entitlements.
