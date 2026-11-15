#!/bin/bash
# Checks whether this Mac can build and install the iOS worker, and says exactly
# what is missing. Run: scripts/ios-preflight.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ok=0; missing=0

say() { printf '%s\n' "$1"; }
check() {
    local label="$1" value="$2"
    if [ -n "$value" ] && [ "$value" != "no" ]; then
        say "  [ok]   $label: $value"; ok=$((ok+1))
    else
        say "  [MISS] $label"; missing=$((missing+1))
    fi
}

say "iOS build preflight — $(date)"
say ""

XCODE=$(xcodebuild -version 2>/dev/null | head -1)
check "full Xcode (xcodebuild)" "$XCODE"
SDK=$(xcrun --sdk iphoneos --show-sdk-version 2>/dev/null)
check "iphoneos SDK" "$SDK"
DEVDIR=$(xcode-select -p 2>/dev/null)
if [ "$DEVDIR" = "/Library/Developer/CommandLineTools" ]; then
    say "  [note] xcode-select points at Command Line Tools, not Xcode.app"
    missing=$((missing+1))
fi
GEN=$(command -v xcodegen >/dev/null 2>&1 && xcodegen --version 2>/dev/null | head -1)
check "xcodegen" "$GEN"
DEVICES=$(xcrun devicectl list devices 2>/dev/null | grep -c "connected" || true)
if [ "${DEVICES:-0}" -gt 0 ]; then
    say "  [ok]   connected devices: $DEVICES"; ok=$((ok+1))
else
    check "connected, trusted iOS device" ""
fi
FREE=$(df -g . | awk 'NR==2 {print $4}')
if [ "${FREE:-0}" -ge 25 ]; then
    say "  [ok]   free disk: ${FREE} GB"
else
    say "  [warn] free disk: ${FREE} GB — Xcode needs ~20 GB, builds need ~10 GB more"
    missing=$((missing+1))
fi
SIGNED=$(security find-identity -v -p codesigning 2>/dev/null | grep -c "Apple Development\|Apple Distribution" || true)
if [ "${SIGNED:-0}" -gt 0 ]; then
    say "  [ok]   signing identities: $SIGNED"
else
    check "Apple Development signing identity" ""
fi

say ""
if [ "$missing" -eq 0 ]; then
    say "Everything is present. Build and install with:"
    say "  ./swift/build-and-install-ios.command"
else
    say "$missing item(s) missing. To unblock, in order:"
    say "  1. Install Xcode from the App Store (~15–20 GB), open it once, accept the licence."
    say "  2. sudo xcode-select -s /Applications/Xcode.app/Contents/Developer"
    say "  3. Xcode > Settings > Accounts: add your Apple ID."
    say "  4. Connect the iPhone/iPad by cable, unlock, Trust, enable Developer Mode."
    say "  5. brew install xcodegen"
    say "  6. ./swift/build-and-install-ios.command   (prompts for Team ID + device UDID)"
    say ""
    say "Heads-up on Apple terms: a free Apple ID signs apps that expire after 7 days"
    say "and must be reinstalled; a paid Developer Program membership (\$99/yr) is what"
    say "makes an install that keeps working, and is required to give a build to your"
    say "wife's iPhone without plugging it into this Mac."
fi
say ""
say "The shared worker code already compiles and runs here as a macOS binary:"
say "  swift/build-macos.sh && ./swift/build/meshworker-swift --help"
exit 0
