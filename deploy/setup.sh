#!/usr/bin/env bash
# One-time setup on an Ubuntu/Debian VPS. Run from the project folder:
#     bash deploy/setup.sh
# Installs Python, creates the venv, checks Binance is reachable from this server, runs the offline
# tests, and installs two systemd services that start on boot and restart if they crash:
#     binance-bot        the trading bot (main.py)
#     binance-dashboard  the dashboard on 127.0.0.1:8050 (reach it through an SSH tunnel)
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN_USER="${SUDO_USER:-$(id -un)}"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
cd "$APP_DIR"
echo "==> Project: $APP_DIR (services will run as: $RUN_USER)"

echo "==> Installing system packages"
$SUDO apt-get update -y -qq
$SUDO apt-get install -y -qq python3 python3-venv python3-pip curl ca-certificates >/dev/null

# Small free-tier servers (1 GB RAM) can run out of memory installing pandas; add swap if there is none.
MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
if [ "$MEM_MB" -lt 1600 ] && [ "$(swapon --show | wc -l)" -eq 0 ]; then
  echo "==> Low memory (${MEM_MB} MB): adding a 1 GB swap file"
  $SUDO fallocate -l 1G /swapfile && $SUDO chmod 600 /swapfile
  $SUDO mkswap /swapfile >/dev/null && $SUDO swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | $SUDO tee -a /etc/fstab >/dev/null
fi

echo "==> Creating Python environment"
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "!!  Created .env from .env.example - add your GEMINI_API_KEY to it (nano .env)"
fi
chmod 600 .env
$SUDO chown -R "$RUN_USER" "$APP_DIR"

echo "==> Checking Binance is reachable from this server"
check() {  # 451/403 = Binance blocks this server's country or IP range
  local code; code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$2" || echo 000)
  if [ "$code" = "200" ]; then echo "    OK   $1"; else echo "    FAIL $1 (HTTP $code)"; return 1; fi
}
REACH=0
check "Binance spot"    "https://api.binance.com/api/v3/ping"  || REACH=1
check "Binance futures" "https://fapi.binance.com/fapi/v1/ping" || REACH=1
if [ "$REACH" -ne 0 ]; then
  echo "!!  Binance is not reachable from here. HTTP 451/403 means this server's region is blocked"
  echo "!!  (for example the USA). Use a server in Europe or Asia. Not starting the bot."
fi

echo "==> Running offline tests"
.venv/bin/python test_offline.py | tail -1

echo "==> Installing systemd services"
for svc in binance-bot binance-dashboard binance-tunnel; do
  sed "s#@APP_DIR@#${APP_DIR}#g; s#@USER@#${RUN_USER}#g" "deploy/${svc}.service.in" \
    | $SUDO tee "/etc/systemd/system/${svc}.service" >/dev/null
done
$SUDO systemctl daemon-reload
$SUDO systemctl enable --now binance-dashboard >/dev/null 2>&1

# Phone link: only when the dashboard is protected by a key (it is reachable from the internet)
if grep -qE '^DASHBOARD_TOKEN=.{16,}' .env; then
  if ! command -v cloudflared >/dev/null; then
    echo "==> Installing cloudflared (official Cloudflare release)"
    case "$(dpkg --print-architecture)" in
      arm64) PKG=cloudflared-linux-arm64.deb ;;
      amd64) PKG=cloudflared-linux-amd64.deb ;;
      *) PKG="" ;;
    esac
    if [ -n "$PKG" ]; then
      curl -fsSL -o /tmp/cloudflared.deb "https://github.com/cloudflare/cloudflared/releases/latest/download/${PKG}" \
        && $SUDO dpkg -i /tmp/cloudflared.deb >/dev/null && rm -f /tmp/cloudflared.deb
    fi
  fi
  if command -v cloudflared >/dev/null; then
    $SUDO systemctl enable --now binance-tunnel >/dev/null 2>&1
    echo "==> Phone link service started (get the address with: bash deploy/botctl.sh link)"
  else
    echo "!!  Could not install cloudflared; the phone link is off (the bot is not affected)"
  fi
else
  echo "    Phone link off: set DASHBOARD_TOKEN in .env first (it protects the dashboard)"
fi

if [ "$REACH" -ne 0 ]; then
  exit 1
fi
if grep -qE '^GEMINI_API_KEY=.+' .env || grep -qE '^ANTHROPIC_API_KEY=.+' .env; then
  $SUDO systemctl enable binance-bot >/dev/null 2>&1
  $SUDO systemctl restart binance-bot
  echo "==> Bot started. It starts on boot and restarts itself if it crashes."
else
  $SUDO systemctl enable binance-bot >/dev/null 2>&1
  echo "!!  No AI key in .env yet: add it (nano .env), then: bash deploy/botctl.sh restart"
fi

echo
echo "Done. Useful commands (from $APP_DIR):"
echo "  bash deploy/botctl.sh status     # are both services running?"
echo "  bash deploy/botctl.sh logs       # live bot log (Ctrl+C to leave)"
echo "  bash deploy/botctl.sh restart    # after editing .env or uploading new code"
echo "Dashboard: on your PC run   ssh -N -L 8050:127.0.0.1:8050 ${RUN_USER}@<server-ip>"
echo "           then open        http://127.0.0.1:8050"
