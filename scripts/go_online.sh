#!/bin/bash
# Take the host online for friends (2026-11-21). Ask Butch first: loads real models.
#   bash scripts/go_online.sh [--new-invite] [crew_model] [scout_model]
# - host in PUBLIC mode on 127.0.0.1 only (not your Wi-Fi): reachable just through
#   the tunnel, behind mesh/public.py (invite code, allow-list, limits, upload cap)
# - the invite code (four words + two digits, mesh/invite.py) is kept between runs
#   (a fixed address needs a link that keeps working); --new-invite makes a fresh
#   one and cuts off everyone holding the old one. Friends can open the link or
#   type the code on the front page.
# - permanent address: the named Cloudflare tunnel made by scripts/tunnel_setup.sh
#   (https://nodatacentersjustfriends.com). Without it, falls back to a random
#   https://*.trycloudflare.com quick tunnel. Cloudflare carries the encrypted
#   traffic and can see it decrypted either way.
# - memory watchdog: stops the host if free memory drops below 30%
# - NODATACENTERSJUSTFRIENDS_LAN=1: devices on the home Wi-Fi can also open https://<this Mac>:8800
#   (self-signed certificate, the invite code is still required) and fetch layers
#   at Wi-Fi speed instead of twice through the internet uplink. The tunnel then
#   talks HTTPS to the host. NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS caps the Mac's share of a big
#   crew model (the rest must come from devices).
#   30B on the CAD PC + Mac (11-21):
#     NODATACENTERSJUSTFRIENDS_LAN=1 NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS=13 NODATACENTERSJUSTFRIENDS_DEVICE_SCOUT=0 NODATACENTERSJUSTFRIENDS_MAC_MS=2.2 \
#       bash scripts/go_online.sh models/Qwen3-30B-A3B-2507-AWQ
#   (the Mac measures its own free memory and may take fewer: mesh/memguard.py)
set -e
cd "$(dirname "$0")/.."
NEW=0; [ "$1" = "--new-invite" ] && { NEW=1; shift; }
CREW="${1:-models/Qwen3-1.7B}"; SCOUT="${2:-models/Qwen3-1.7B}"   # one light model, 1.7B (Decision #178); 0.6B is test-only
RUN="${NODATACENTERSJUSTFRIENDS_RUN_DIR:-$HOME/.nodatacentersjustfriends/online}"; mkdir -p "$RUN"; chmod 700 "$RUN"
umask 077
if [ "$NEW" = 1 ] || [ ! -s "$RUN/invite_token" ]; then
  PYTHONPATH=. ./.venv/bin/python -c "from mesh.invite import new_code; print(new_code())" > "$RUN/invite_token"
fi
TOKEN=$(cat "$RUN/invite_token")
# 4-bit crew slices (half the download of 8-bit), the Mac holds its crew layers in 4-bit too
# (--mac-int8 with --bits 4; without it a 1.7B crew sat in fp32 on the GPU, ~10 GB wired, 11-21)
# and ~2/3 of the measured 23.7 Mbps uplink
BIND=127.0.0.1; TLS=""; ORIGIN=http
[ "${NODATACENTERSJUSTFRIENDS_LAN:-0}" = 1 ] && { BIND=0.0.0.0; TLS="--tls"; ORIGIN=https; }
EXTRA=""; [ -n "${NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS:-}" ] && EXTRA="--mac-max-layers $NODATACENTERSJUSTFRIENDS_MAC_MAX_LAYERS"
[ -f "$RUN/host.log" ] && mv -f "$RUN/host.log" "$RUN/host.prev.log"   # keep the last run for diagnosis
NODATACENTERSJUSTFRIENDS_PUBLIC=1 NODATACENTERSJUSTFRIENDS_UPLOAD_MBPS="${NODATACENTERSJUSTFRIENDS_UPLOAD_MBPS:-16}" PYTHONPATH=. ./.venv/bin/python -u -m mesh.cli host \
  --model "$CREW" --host $BIND --port 8800 --token "$TOKEN" --workers 1 --plan "${NODATACENTERSJUSTFRIENDS_PLAN:-auto}" --settle "${NODATACENTERSJUSTFRIENDS_SETTLE:-3}" --light "$SCOUT" --bits 4 --mac-int8 \
  $TLS $EXTRA > "$RUN/host.log" 2>&1 & H=$!
CONF="$RUN/tunnel.yml"
if [ -f "$CONF" ]; then
  URL="https://$(awk '/hostname:/{print $NF; exit}' "$CONF")"
  RUNCONF="$CONF"
  if [ "$ORIGIN" = https ]; then      # host speaks HTTPS (self-signed): same routes, no certificate check on loopback
    RUNCONF="$RUN/tunnel_tls.yml"
    sed -e 's#service: http://127.0.0.1:8800#service: https://127.0.0.1:8800\n    originRequest:\n      noTLSVerify: true#' "$CONF" \
      | awk '{gsub(/\\n/,"\n"); print}' > "$RUNCONF"
  fi
  cloudflared tunnel --no-autoupdate --config "$RUNCONF" run > "$RUN/tunnel.log" 2>&1 & T=$!
else
  URL=""
  cloudflared tunnel --no-autoupdate --url $ORIGIN://127.0.0.1:8800 ${TLS:+--no-tls-verify} > "$RUN/tunnel.log" 2>&1 & T=$!
fi
trap 'kill $H $T 2>/dev/null' EXIT
( while kill -0 $H 2>/dev/null; do f=$(memory_pressure | awk '/free percentage/{gsub("%","",$NF);print $NF}');
    echo "$(date +%H:%M:%S) free=$f% host_rss=$(( $(ps -o rss= -p $H) / 1024 ))MB" >> "$RUN/mem.log";
    [ "$f" -lt 30 ] && { echo "WATCHDOG: free memory $f% -> stopping the host" >> "$RUN/mem.log"; kill -9 $H; }; sleep 5; done ) &
until /usr/bin/grep -q waiting_for_workers "$RUN/host.log"; do kill -0 $H 2>/dev/null || { tail -5 "$RUN/host.log"; exit 1; }; sleep 1; done
if [ -z "$URL" ]; then
  for i in $(seq 1 60); do URL=$(/usr/bin/grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$RUN/tunnel.log" | head -1); [ -n "$URL" ] && break; sleep 1; done
  [ -z "$URL" ] && { echo "tunnel did not come up"; tail -5 "$RUN/tunnel.log"; exit 1; }
else
  for i in $(seq 1 60); do /usr/bin/grep -q "Registered tunnel connection" "$RUN/tunnel.log" && break; sleep 1; done
  /usr/bin/grep -q "Registered tunnel connection" "$RUN/tunnel.log" || { echo "tunnel did not connect"; tail -5 "$RUN/tunnel.log"; exit 1; }
fi
echo "$URL/?token=$TOKEN" > "$RUN/invite_link.txt"
echo "ONLINE: $URL"
[ "$ORIGIN" = https ] && echo "HOME WI-FI: https://$(ipconfig getifaddr en0 2>/dev/null || echo '<this Mac>'):8800 (accept the certificate warning once, then the code)"
echo "INVITE (secret): code in $RUN/invite_token, link in $RUN/invite_link.txt"
wait $H
