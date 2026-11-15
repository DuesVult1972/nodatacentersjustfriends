#!/bin/bash
# Build and install the iOS worker on a connected, trusted device.
#
# Requires (none of this exists in the environment where this repo was prepared):
#   - full Xcode 15+ selected via `sudo xcode-select -s /Applications/Xcode.app`
#   - an Apple ID signed into Xcode > Settings > Accounts (or a paid team)
#   - a connected, unlocked device with Developer Mode enabled
#
# Usage: ./build-and-install-ios.command
#        (prompts for your 10-character Team ID)
set -euo pipefail
cd "$(dirname "$0")/ios"

if ! command -v xcodebuild >/dev/null 2>&1; then
    echo "xcodebuild not found. Install full Xcode from the App Store, then run:"
    echo "  sudo xcode-select -s /Applications/Xcode.app/Contents/Developer"
    exit 1
fi

if ! xcodebuild -version >/dev/null 2>&1; then
    echo "Active developer directory is Command Line Tools, not Xcode:"
    echo "  sudo xcode-select -s /Applications/Xcode.app/Contents/Developer"
    exit 1
fi

if ! command -v xcodegen >/dev/null 2>&1; then
    echo "xcodegen missing. Install it with: brew install xcodegen"
    exit 1
fi

read -r -p "Apple Team ID (10 characters): " TEAM_ID
if [ -z "${TEAM_ID}" ]; then
    echo "A Team ID is required for signing."
    exit 1
fi

xcodegen generate

echo "Connected devices:"
xcrun devicectl list devices || true
read -r -p "Device UDID to install on: " UDID
if [ -z "${UDID}" ]; then
    echo "A device UDID is required."
    exit 1
fi

xcodebuild \
    -project MeshWorker.xcodeproj \
    -scheme MeshWorker \
    -configuration Release \
    -destination "id=${UDID}" \
    -derivedDataPath build \
    DEVELOPMENT_TEAM="${TEAM_ID}" \
    CODE_SIGN_STYLE=Automatic \
    -allowProvisioningUpdates \
    build

APP="build/Build/Products/Release-iphoneos/MeshWorker.app"
if [ ! -d "${APP}" ]; then
    echo "Build succeeded but ${APP} is missing."
    exit 1
fi

xcrun devicectl device install app --device "${UDID}" "${APP}"

echo
echo "Installed. Next steps:"
echo "  1. Copy the Qwen3-0.6B folder (config.json + model.safetensors) into the app's"
echo "     Documents directory: Finder > device > Files > Mesh Worker."
echo "  2. Open the app, paste the worker token printed by the Mac coordinator,"
echo "     set the layer range the coordinator planned for this device, tap Start."
echo "  3. The coordinator must list this device's LAN IP, port and token in its"
echo "     workers JSON; there is no automatic discovery yet."
