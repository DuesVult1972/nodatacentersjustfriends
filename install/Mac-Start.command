#!/bin/bash
# Nodatacentersjustfriends — start the chat window on this Mac.
#
# Local only: every layer runs on this machine. For a cluster with friends' PCs use
# Mac-Start-Cluster.command instead.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

if [ ! -x .venv/bin/python ]; then
    echo "Not installed yet — double-click 'install/Mac-Install.command' first."
    read -r -p "Press return to close… " _
    exit 1
fi

# Pick a free port starting at 8765.
PORT=8765
while lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do
    PORT=$((PORT + 1))
    [ "$PORT" -gt 8800 ] && { echo "no free port near 8765"; exit 1; }
done

MODEL_PATH=$(.venv/bin/python - <<'PY'
import json, pathlib
try:
    cfg = json.loads(pathlib.Path("nodes.json").read_text())
    print(cfg.get("model_path", "models/Qwen3-0.6B"))
except Exception:
    print("models/Qwen3-0.6B")
PY
)

echo "starting Nodatacentersjustfriends on http://127.0.0.1:$PORT  (model: $MODEL_PATH)"
echo "leave this window open; close it to stop."
( sleep 6; open "http://127.0.0.1:$PORT" ) &
PYTHONPATH=. exec .venv/bin/python -m mesh.cli web --model "$MODEL_PATH" --port "$PORT"
