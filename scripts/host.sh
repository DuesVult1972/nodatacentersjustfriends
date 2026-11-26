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
    # one host at a time (Decision #184): another machine already serving the tunnel
    # is the host; this one waits as a standby instead of splitting the devices
    if [ -f "$RUN/tunnel.yml" ] && [ "${NODATACENTERSJUSTFRIENDS_FORCE:-0}" != 1 ]; then
      TUN=$(awk '/^tunnel:/{print $2; exit}' "$RUN/tunnel.yml")
      # a connector this machine just stopped can stay listed for a few seconds: look for 30 s
      for i in 1 2 3 4 5 6; do
        LIVE=$(PYTHONPATH=. ./.venv/bin/python -c "from mesh.hostswitch import cloudflare_connected as c; print(c('$TUN'))" 2>/dev/null)
        [ "$LIVE" = "True" ] || break; sleep 5
      done
      if [ "$LIVE" = "True" ]; then echo "Another machine is the host right now (the tunnel has a live connector)."; echo "Run: bash scripts/host.sh standby"; exit 1; fi
      [ "$LIVE" = "None" ] && echo "(couldn't check the tunnel for another host; starting anyway)"
    fi
    : > "$OUT"
    NODATACENTERSJUSTFRIENDS_LAN="${NODATACENTERSJUSTFRIENDS_LAN:-1}" \
    NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS="${NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS:-4}" \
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
  handoff)
    # move the host to the standby machine: finish answers in progress, then stop
    running || { echo "Host is not running."; exit 1; }
    for U in https://127.0.0.1:8800 http://127.0.0.1:8800; do curl -sk -m 5 -X POST "$U/host/handoff" >/dev/null 2>&1 && break; done
    echo "No new questions now; finishing answers in progress (up to 2 minutes)..."
    for i in $(seq 1 150); do
      curl -sk -m 3 https://127.0.0.1:8800/status 2>/dev/null | grep -q '"handed_off": true' && break
      curl -s -m 3 http://127.0.0.1:8800/status 2>/dev/null | grep -q '"handed_off": true' && break
      sleep 1
    done
    "$0" stop >/dev/null
    echo "Handed off. The standby takes over in about 10 seconds; devices follow by themselves." ;;
  standby)
    # this machine waits to take over (needs, copied once from the host machine: tunnel.yml,
    # the tunnel's credentials file, host_key and invite_token in $RUN)
    [ -f "$RUN/tunnel.yml" ] || { echo "Copy tunnel.yml, the tunnel credentials, host_key and invite_token from the host first."; exit 1; }
    TUN=$(awk '/^tunnel:/{print $2; exit}' "$RUN/tunnel.yml")
    URL="https://$(awk '/hostname:/{print $NF; exit}' "$RUN/tunnel.yml")"
    nohup env PYTHONPATH=. ./.venv/bin/python -u -m mesh.cli standby --url "$URL" --tunnel "$TUN" \
      --start "bash scripts/host.sh start" > "$RUN/standby.log" 2>&1 &
    echo $! > "$RUN/standby.pid"
    echo "Standby: watching $URL; takes over if the host hands off or goes silent (log: $RUN/standby.log)." ;;
  status)
    if running || [ -n "$(leftovers)" ]; then
      echo "Host is RUNNING."; grep -E "^(ONLINE|HOME)" "$OUT" 2>/dev/null; tail -1 "$RUN/mem.log" 2>/dev/null
    else echo "Host is stopped."; fi ;;
  *) echo "usage: bash scripts/host.sh start|stop|status|handoff|standby"; exit 2 ;;
esac
