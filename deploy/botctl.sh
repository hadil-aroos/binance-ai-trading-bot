#!/usr/bin/env bash
# Day-to-day control of the bot on the server:  bash deploy/botctl.sh <command>
set -uo pipefail
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
cd "$(dirname "$0")/.."
SERVICES="binance-bot binance-dashboard"
systemctl list-unit-files binance-tunnel.service >/dev/null 2>&1 && systemctl is-enabled binance-tunnel >/dev/null 2>&1 \
  && SERVICES="$SERVICES binance-tunnel"

link() {  # the quick tunnel's address changes when it restarts; read it from cloudflared's metrics
  local host key
  host=$(curl -s -m 5 http://127.0.0.1:20241/quicktunnel | sed -n 's/.*"hostname":"\([^"]*\)".*/\1/p')
  key=$(sed -n 's/^DASHBOARD_TOKEN=//p' .env | tr -d '\r')
  if [ -z "$host" ]; then echo "Phone link not ready (is binance-tunnel running? bash deploy/botctl.sh status)"; return 1; fi
  echo "https://${host}/?key=${key}"
  echo "(private: anyone with this link can view the dashboard)"
}

case "${1:-}" in
  status)  systemctl status $SERVICES --no-pager -n 0 ;;
  logs)    journalctl -u binance-bot -f -n 80 --no-pager ;;
  trades)  grep -E "OPENED|CLOSED|ADDED|FUNDING" <(journalctl -u binance-bot --no-pager) | tail -n 40 ;;
  link)    link ;;
  start|stop|restart)
           $SUDO systemctl "$1" $SERVICES && echo "$1: done"
           [ "$1" != "stop" ] && echo "The phone link may have changed: bash deploy/botctl.sh link" ;;
  test)    .venv/bin/python test_offline.py | tail -1 ;;
  scan)    .venv/bin/python main.py --scan ;;
  check)   .venv/bin/python main.py --check-llm ;;
  *)       echo "usage: bash deploy/botctl.sh {status|logs|trades|link|start|stop|restart|test|scan|check}"; exit 1 ;;
esac
