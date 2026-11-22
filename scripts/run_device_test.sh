#!/bin/bash
# Tomorrow's one device test: host + automatic test run. Devices open
#   https://<Mac>.local:8780/worker?token=nodatacentersjustfriends&name=device
# Usage: scripts/run_device_test.sh [min_devices]
cd "$(dirname "$0")/.." || exit 1
MIN=${1:-3}
STAMP=$(date +%Y%m%d_%H%M)
LOG="logs/device_test_$STAMP.log"
mkdir -p logs
pkill -f "mesh.cli host" 2>/dev/null; sleep 1
# drafters: first = default (bigger 1.7B guesses the 14B better), second = comparison
if [ -d models/Qwen3-1.7B ] && python3 scripts/model_complete.py models/Qwen3-1.7B; then
  export NODATACENTERSJUSTFRIENDS_DRAFT="models/Qwen3-1.7B,models/Qwen3-0.6B"
else
  export NODATACENTERSJUSTFRIENDS_DRAFT="models/Qwen3-0.6B"
fi
echo "drafters: $NODATACENTERSJUSTFRIENDS_DRAFT"
# MacBook Q4 layers really take ~3.3 ms (its speed check times float16); the
# laptop may hold far more than the old 1.5 GB budget (memtest: no limit hit),
# so start it at 3 GB and let crash-learning correct it.
NODATACENTERSJUSTFRIENDS_MAC_MS=3.3 PYTHONPATH=. nohup ./.venv/bin/python -u -m mesh.cli host \
  --model models/Qwen3-14B-AWQ --bits 4 --workers "$MIN" --plan throughput \
  --mac-int8 --mac-max-layers 30 --desktop-budget-mb 3000 --budget desktop-webgl=800 \
  --draft-model "$NODATACENTERSJUSTFRIENDS_DRAFT" --port 8780 --tls --chat --token=nodatacentersjustfriends > "$LOG" 2>&1 &
echo "host log: $LOG"
sleep 8
grep -o '"worker_page": "[^"]*"' "$LOG"
TESTSCRIPT=scripts/motherboard_test.py
[ "$TEST" = "spare" ] && TESTSCRIPT=scripts/spare_test.py
PYTHONPATH=. ./.venv/bin/python -u $TESTSCRIPT https://localhost:8780 "$LOG" \
  | tee "logs/device_test_$STAMP.txt"
mv motherboard_report_*.json logs/ 2>/dev/null
