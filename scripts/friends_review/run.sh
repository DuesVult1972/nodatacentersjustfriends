#!/bin/bash
# Hands-on review of the Friends pages: real Chrome, real clicks/taps/keys, phone emulation,
# plus the server state behind each step. Starts three DEMO servers (full, empty, non-host).
#   bash scripts/friends_review/run.sh [out_dir]
set -e
cd "$(dirname "$0")/../.."
OUT="${1:-$(mktemp -d)}"; mkdir -p "$OUT"
export NODATACENTERSJUSTFRIENDS_SIGNATURES="$OUT/signatures.jsonl"   # the review's saved devices stay out of ~/.nodatacentersjustfriends
PYTHONPATH=. ./.venv/bin/python scripts/friends_demo.py --port 8790 > "$OUT/demo_a.log" 2>&1 & A=$!
PYTHONPATH=. ./.venv/bin/python scripts/friends_demo.py --port 8791 --empty > "$OUT/demo_b.log" 2>&1 & E=$!
NODATACENTERSJUSTFRIENDS_LOCAL_IS_HOST=0 PYTHONPATH=. ./.venv/bin/python scripts/friends_demo.py --port 8792 > "$OUT/demo_c.log" 2>&1 & C=$!
trap 'kill $A $E $C 2>/dev/null' EXIT
sleep 2
node scripts/friends_review/review.mjs "$OUT" | tee "$OUT/review_out.txt" | grep -E "^FAIL|passed"
echo "screenshots + results: $OUT"
