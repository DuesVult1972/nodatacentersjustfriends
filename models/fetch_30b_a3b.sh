#!/bin/bash
# Qwen3-30B-A3B-Instruct-2507, 4-bit (compressed-tensors, symmetric g128). Resumable.
# Usage: fetch_30b_a3b.sh [file ...]   (default: everything)
cd "$(dirname "$0")/Qwen3-30B-A3B-2507-AWQ"
R=stelterlab/Qwen3-30B-A3B-Instruct-2507-AWQ
BASE="https://huggingface.co/$R/resolve/main"
get() { for t in $(seq 1 30); do curl -fsSL --retry 5 --speed-time 20 --speed-limit 20000 -C - -o "$1" "$BASE/$1" && { echo "done $1"; return; }; sleep 3; done; echo "FAILED $1"; }
FILES="$@"
[ -z "$FILES" ] && FILES=$(curl -s https://huggingface.co/api/models/$R/tree/main | python3 -c "import sys,json;[print(x['path']) for x in json.load(sys.stdin) if x['type']=='file' and not x['path'].startswith('.')]")
for f in $FILES; do get "$f" & done
wait; echo BATCH_DONE
