#!/bin/bash
# Qwen3-30B-A3B (mixture of experts) on the laptop + MacBook. Open on the laptop + 2 iPhones:
#   https://<Mac>.local:8780/worker?token=nodatacentersjustfriends&name=device
# Phones take 1 layer each (351 MB vs their ~400 MB page limit).
# Usage: scripts/run_moe_test.sh
cd "$(dirname "$0")/.." || exit 1
M=models/Qwen3-30B-A3B-2507-AWQ
python3 scripts/model_complete.py $M || { echo "model not fully downloaded yet"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M)
LOG="logs/moe_test_$STAMP.log"
mkdir -p logs
pkill -f "mesh.cli host" 2>/dev/null; sleep 1
export NODATACENTERSJUSTFRIENDS_DRAFT="models/Qwen3-0.6B"
# Mac MoE layer 2.2 ms measured (8 experts, packed 4-bit, gate+up fused); Mac keeps <= 29 layers packed 4-bit (MPS limit 12.7 GB);
# laptop: Intel iGPU ran out of video memory at 9.8 GB (11-19) and at 6.7 GB -> 5.6 GB (16 layers) + 1 layer per iPhone; Mac 30
NODATACENTERSJUSTFRIENDS_MAC_MS=2.2 PYTHONPATH=. nohup ./.venv/bin/python -u -m mesh.cli host \
  --model $M --bits 4 --workers 3 --plan throughput --mac-int8 --mac-max-layers 30 \
  --desktop-budget-mb 5600 --draft-model "$NODATACENTERSJUSTFRIENDS_DRAFT" --port 8780 --tls --chat \
  --token=nodatacentersjustfriends > "$LOG" 2>&1 &
echo "host log: $LOG"
sleep 10
grep -o '"worker_page": "[^"]*"' "$LOG"
PYTHONPATH=. ./.venv/bin/python -u scripts/spare_test.py https://localhost:8780 "$LOG" \
  | tee "logs/moe_test_$STAMP.txt"
