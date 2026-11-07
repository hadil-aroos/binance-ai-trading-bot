#!/usr/bin/env bash
# Day-to-day control of the bot on the server:  bash deploy/botctl.sh <command>
set -uo pipefail
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
cd "$(dirname "$0")/.."
SERVICES="binance-bot binance-dashboard"

case "${1:-}" in
  status)  systemctl status $SERVICES --no-pager -n 0 ;;
  logs)    journalctl -u binance-bot -f -n 80 --no-pager ;;
  trades)  grep -E "OPENED|CLOSED|ADDED|FUNDING" <(journalctl -u binance-bot --no-pager) | tail -n 40 ;;
  start|stop|restart)
           $SUDO systemctl "$1" $SERVICES && echo "$1: done" ;;
  test)    .venv/bin/python test_offline.py | tail -1 ;;
  scan)    .venv/bin/python main.py --scan ;;
  check)   .venv/bin/python main.py --check-llm ;;
  *)       echo "usage: bash deploy/botctl.sh {status|logs|trades|start|stop|restart|test|scan|check}"; exit 1 ;;
esac
