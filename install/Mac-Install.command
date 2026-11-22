#!/bin/bash
# Double-click to install Nodatacentersjustfriends on this Mac (nothing system-wide, no sudo).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
./.venv/bin/python --version >/dev/null 2>&1
PY="./.venv/bin/python"
if [ ! -x "$PY" ]; then PY="python3"; fi
"$PY" install/install.py "$@" 2>&1 | tee -a install.log
