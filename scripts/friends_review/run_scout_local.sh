#!/bin/bash
# REAL on-device Scout test (loads Qwen3-0.6B: host ~1 GB + Chrome GPU ~0.5 GB; ask Butch first).
#   bash scripts/friends_review/run_scout_local.sh [out_dir]
set -e
cd "$(dirname "$0")/../.."
OUT="${1:-$(mktemp -d)}"; mkdir -p "$OUT"; echo start > "$OUT/mem.txt"
PYTHONPATH=. ./.venv/bin/python -u -m mesh.cli host --model models/Qwen3-0.6B --host 127.0.0.1 --port 8800 \
  --token e2e --workers 1 --chat --plan auto --light models/Qwen3-0.6B > "$OUT/host.log" 2>&1 & H=$!
trap 'kill $H 2>/dev/null' EXIT
until grep -q waiting_for_workers "$OUT/host.log"; do sleep 1; done
until grep -q light_ready "$OUT/host.log"; do sleep 1; done
( while kill -0 $H 2>/dev/null; do f=$(memory_pressure | awk '/free percentage/{gsub("%","",$NF);print $NF}');
    echo "free=$f% host_rss=$(( $(ps -o rss= -p $H) / 1024 ))MB" > "$OUT/mem.txt"; [ "$f" -lt 35 ] && kill -9 $H; sleep 1; done ) &
node scripts/friends_review/scout_local_real.mjs "$OUT" | tee "$OUT/out.txt" | grep -E "^PASS|^FAIL|passed|SCOUT"
echo "MEM: $(cat "$OUT/mem.txt")"
kill $H 2>/dev/null; sleep 1
REF=$(./.venv/bin/python scripts/scout_parity.py "Name three colors of the rainbow." 40 2>/dev/null | sed -n 's/^REFERENCE: //p')
DEV=$(cat "$OUT/device_text.txt")
echo "REFERENCE: $REF"; echo "DEVICE:    $DEV"
[ "$REF" = "$DEV" ] && echo "PASS device words == float32 reference (same 4-bit weights)" || echo "FAIL device words differ from the reference"
