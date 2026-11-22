#!/bin/bash
# REAL end-to-end (loads Qwen3-0.6B twice, ~1 GB host + a headless Chrome device; ask Butch first).
# Host in strict mode (NODATACENTERSJUSTFRIENDS_LOCAL_IS_HOST=0) so contribution unlocking the crew is tested honestly.
#   bash scripts/friends_review/run_real.sh [out_dir]
set -e
cd "$(dirname "$0")/../.."
OUT="${1:-$(mktemp -d)}"; mkdir -p "$OUT"; echo "start" > "$OUT/mem.txt"
NODATACENTERSJUSTFRIENDS_LOCAL_IS_HOST=0 PYTHONPATH=. ./.venv/bin/python -u -m mesh.cli host --model models/Qwen3-0.6B \
  --host 127.0.0.1 --port 8800 --token e2e --workers 1 --chat --plan auto --light models/Qwen3-0.6B > "$OUT/host.log" 2>&1 & H=$!
trap 'kill $H 2>/dev/null' EXIT
until grep -q waiting_for_workers "$OUT/host.log"; do sleep 1; done
( while kill -0 $H 2>/dev/null; do f=$(memory_pressure | awk '/free percentage/{gsub("%","",$NF);print $NF}');
    echo "free=$f% host_rss=$(( $(ps -o rss= -p $H) / 1024 ))MB" > "$OUT/mem.txt"; [ "$f" -lt 35 ] && kill -9 $H; sleep 1; done ) &
node scripts/friends_review/e2e_real.mjs "$OUT" | tee "$OUT/e2e_out.txt" | grep -E "^FAIL|passed|CREW ANSWER|SCOUT QUESTION"
