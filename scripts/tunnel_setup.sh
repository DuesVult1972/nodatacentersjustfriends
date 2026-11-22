#!/bin/bash
# One-time: the permanent address for the host (2026-11-21).
#   cloudflared tunnel login        (Butch, once: authorizes the domain in the browser)
#   bash scripts/tunnel_setup.sh [domain]
# Creates the named tunnel "ndcjf", points the bare domain and www at it (DNS
# records in Cloudflare) and writes ~/.nodatacentersjustfriends/online/tunnel.yml. Hubs stay
# invisible: one public address for everyone.
set -e
DOMAIN="${1:-nodatacentersjustfriends.com}"
NAME=ndcjf
RUN="${NODATACENTERSJUSTFRIENDS_RUN_DIR:-$HOME/.nodatacentersjustfriends/online}"; mkdir -p "$RUN"; chmod 700 "$RUN"; umask 077
[ -f "$HOME/.cloudflared/cert.pem" ] || { echo "run 'cloudflared tunnel login' first"; exit 1; }
cloudflared tunnel info "$NAME" >/dev/null 2>&1 || cloudflared tunnel create "$NAME"
ID=$(cloudflared tunnel list -o json | python3 -c "import json,sys; print([t['id'] for t in json.load(sys.stdin) if t['name']=='$NAME'][0])")
cloudflared tunnel route dns "$NAME" "$DOMAIN"
cloudflared tunnel route dns "$NAME" "www.$DOMAIN"
cat > "$RUN/tunnel.yml" <<EOF
tunnel: $ID
credentials-file: $HOME/.cloudflared/$ID.json
ingress:
  - hostname: $DOMAIN
    service: http://127.0.0.1:8800
  - hostname: www.$DOMAIN
    service: http://127.0.0.1:8800
  - service: http_status:404
EOF
echo "tunnel $NAME ($ID) -> https://$DOMAIN and https://www.$DOMAIN"
