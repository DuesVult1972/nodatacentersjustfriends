#!/bin/bash
# Build the native Swift + Metal mesh worker for macOS.
# Requires only the Command Line Tools (no Xcode): Metal kernels are compiled
# from source at runtime with device.makeLibrary(source:).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
swiftc -O -whole-module-optimization \
    -target arm64-apple-macos13.0 \
    Sources/*.swift \
    -o build/meshworker-swift
echo "built $(pwd)/build/meshworker-swift"
