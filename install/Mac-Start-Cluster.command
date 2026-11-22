#!/bin/bash
# Nodatacentersjustfriends — start the chat window against the cluster in nodes.json.
#
# Checks the peers first (doctor), refuses to start if one is down, then serves the
# web UI. Use Mac-Start.command for a local-only session.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

if [ ! -x .venv/bin/python ]; then
    echo "Not installed yet — double-click 'install/Mac-Install.command' first."
    read -r -p "Press return to close… " _
    exit 1
fi
if [ ! -f nodes.json ]; then
    echo "No nodes.json. Run 'install/Mac-Install.command' or copy the snippet from"
    echo "the Windows installer (see docs/INSTALL.md)."
    read -r -p "Press return to close… " _
    exit 1
fi

echo "checking peers…"
if ! PYTHONPATH=. .venv/bin/python -m mesh.cli doctor --nodes nodes.json; then
    echo
    echo "One or more peers are unreachable — fix that before starting."
    echo "(Tailscale up? worker running on the PC? firewall?)"
    read -r -p "Press return to close… " _
    exit 1
fi

PORT=8765
while lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do
    PORT=$((PORT + 1))
    [ "$PORT" -gt 8800 ] && { echo "no free port near 8765"; exit 1; }
done

echo "starting Nodatacentersjustfriends on http://127.0.0.1:$PORT"
( sleep 6; open "http://127.0.0.1:$PORT" ) &
PYTHONPATH=. exec .venv/bin/python -m mesh.cli web --nodes nodes.json --port "$PORT"
