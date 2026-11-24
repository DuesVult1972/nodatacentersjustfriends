#!/bin/bash
# One-button host control (2026-11-22).
#   bash scripts/host.sh start   # 30B crew on the CAD PC + Mac, online at nodatacentersjustfriends.com
#   bash scripts/host.sh stop    # host + tunnel + memory watchdog down
#   bash scripts/host.sh status
# Desktop shortcuts "Start Host.command" / "Stop Host.command" call this.
# Override the model or flags the same way go_online.sh takes them, e.g.
#   NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS=10 bash scripts/host.sh start
cd "$(dirname "$0")/.."
RUN="${NODATACENTERSJUSTFRIENDS_RUN_DIR:-$HOME/.nodatacentersjustfriends/online}"; mkdir -p "$RUN"
PIDF="$RUN/go_online.pid"; OUT="$RUN/go_online.out"
MODEL="${MODEL:-models/Qwen3-30B-A3B-2507-AWQ}"
# Scout = the backup brain on the Mac. While the CAD PC is off (crew down) Scout answers
# everything; when the PC tab reconnects the 30B crew loads by itself and takes the deep
# questions again. 1.7B (13 words/s on the Mac, ~0.8 GB more than 0.6B) so the backup is decent.
SCOUT="${SCOUT:-models/Qwen3-1.7B}"

running() { [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
leftovers() { pgrep -f "mesh.cli host .*--port 8800" ; pgrep -f "cloudflared tunnel --no-autoupdate .*$RUN"; }

case "$1" in
  start)
    if running || [ -n "$(leftovers)" ]; then echo "Host is already running. Stop it first."; exit 1; fi
    : > "$OUT"
    NODATACENTERSJUSTFRIENDS_LAN="${NODATACENTERSJUSTFRIENDS_LAN:-1}" \
    NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS="${NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS:-13}" \
    NODATACENTERSJUSTFRIENDS_DEVICE_SCOUT="${NODATACENTERSJUSTFRIENDS_DEVICE_SCOUT:-phones}" \
    NODATACENTERSJUSTFRIENDS_SCOUT_BITS="${NODATACENTERSJUSTFRIENDS_SCOUT_BITS:-8}" \
    NODATACENTERSJUSTFRIENDS_MAC_MS="${NODATACENTERSJUSTFRIENDS_MAC_MS:-2.2}" \
      nohup bash scripts/go_online.sh "$MODEL" "$SCOUT" > "$OUT" 2>&1 &
    echo $! > "$PIDF"
    echo "Starting the host (crew $MODEL, Scout $SCOUT)... the Mac loads its layers first (a minute or two)."
    for i in $(seq 1 600); do
      if grep -q "^ONLINE:" "$OUT"; then cat "$OUT"; echo; echo "Host is up. Devices reconnect by themselves."; exit 0; fi
      running || { echo "Host failed to start:"; tail -15 "$OUT"; tail -15 "$RUN/host.log" 2>/dev/null; rm -f "$PIDF"; exit 1; }
      sleep 1
    done
    echo "Still starting after 10 minutes; check $RUN/host.log"; exit 1 ;;
  stop)
    if running; then kill "$(cat "$PIDF")" 2>/dev/null; fi
    sleep 2
    L=$(leftovers); [ -n "$L" ] && kill $L 2>/dev/null
    sleep 2
    L=$(leftovers); [ -n "$L" ] && kill -9 $L 2>/dev/null
    rm -f "$PIDF"
    echo "Host stopped." ;;
  status)
    if running || [ -n "$(leftovers)" ]; then
      echo "Host is RUNNING."; grep -E "^(ONLINE|HOME)" "$OUT" 2>/dev/null; tail -1 "$RUN/mem.log" 2>/dev/null
    else echo "Host is stopped."; fi ;;
  *) echo "usage: bash scripts/host.sh start|stop|status"; exit 2 ;;
esac
