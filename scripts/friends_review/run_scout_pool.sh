#!/bin/bash
# REAL Scout-pool test (ask Butch first). Host: Qwen3-0.6B crew + 0.6B Scout (~1.5 GB);
# two headless Chrome devices (memory test capped at 2 GB each, freed right away).
#   bash scripts/friends_review/run_scout_pool.sh [out_dir]
set -e
cd "$(dirname "$0")/../.."
OUT="${1:-$(mktemp -d)}"; mkdir -p "$OUT"; echo start > "$OUT/mem.txt"
NODATACENTERSJUSTFRIENDS_LOCAL_IS_HOST=0 NODATACENTERSJUSTFRIENDS_SPIKE_MAX_MB=2048 PYTHONPATH=. ./.venv/bin/python -u -m mesh.cli host --model models/Qwen3-0.6B --host 127.0.0.1 \
  --port 8800 --token e2e --workers 2 --chat --plan auto --light models/Qwen3-0.6B > "$OUT/host.log" 2>&1 & H=$!
trap 'kill $H 2>/dev/null' EXIT
until grep -q waiting_for_workers "$OUT/host.log"; do sleep 1; done
( while kill -0 $H 2>/dev/null; do f=$(memory_pressure | awk '/free percentage/{gsub("%","",$NF);print $NF}');
    echo "free=$f% host_rss=$(( $(ps -o rss= -p $H) / 1024 ))MB" >> "$OUT/mem.txt"; [ "$f" -lt 35 ] && kill -9 $H; sleep 2; done ) &
node scripts/friends_review/scout_pool_real.mjs "$OUT" | tee "$OUT/out.txt" | grep -E "^PASS|^FAIL|passed|SCOUT|TIMEOUT"
echo "MEM (lowest free):"; sort -t= -k2 -n "$OUT/mem.txt" | head -1
kill $H 2>/dev/null; sleep 1
REF=$(./.venv/bin/python scripts/scout_parity.py "Name three colors of the rainbow." 40 --keep-embed 2>/dev/null | sed -n 's/^REFERENCE: //p')
echo "REFERENCE (4-bit layers, Mac edges): $REF"; echo "POOL:                               $(cat "$OUT/pool_text.txt")"
