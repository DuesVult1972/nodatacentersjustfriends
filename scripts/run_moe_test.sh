#!/bin/bash
# Qwen3-30B-A3B (mixture of experts) on the laptop + MacBook. Open on the LAPTOP only:
#   https://<Mac>.local:8780/worker?token=qwenmesh&name=device
# Phones sit this one out: one expert layer (~330 MB) nearly fills a phone's budget.
# Usage: scripts/run_moe_test.sh
cd "$(dirname "$0")/.." || exit 1
M=models/Qwen3-30B-A3B-2507-AWQ
python3 scripts/model_complete.py $M || { echo "model not fully downloaded yet"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M)
LOG="logs/moe_test_$STAMP.log"
mkdir -p logs
pkill -f "mesh.cli host" 2>/dev/null; sleep 1
export QWENMESH_DRAFT="models/Qwen3-0.6B"
# Mac MoE layer 2.2 ms measured (8 experts, packed 4-bit, gate+up fused); Mac keeps <= 20 layers packed 4-bit;
# the laptop starts at a 10 GB budget (memtest held 16 GB), crash-learning corrects
QWENMESH_MAC_MS=2.2 PYTHONPATH=. nohup ./.venv/bin/python -u -m mesh.cli host \
  --model $M --bits 4 --workers 1 --plan throughput --mac-int8 --mac-max-layers 20 \
  --desktop-budget-mb 10000 --draft-model "$QWENMESH_DRAFT" --port 8780 --tls --chat \
  --token=qwenmesh > "$LOG" 2>&1 &
echo "host log: $LOG"
sleep 10
grep -o '"worker_page": "[^"]*"' "$LOG"
PYTHONPATH=. ./.venv/bin/python -u scripts/spare_test.py https://localhost:8780 "$LOG" \
  | tee "logs/moe_test_$STAMP.txt"
