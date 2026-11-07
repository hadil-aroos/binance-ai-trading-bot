"""Local dashboard over state.json and decisions.jsonl.

    python dashboard.py              # http://127.0.0.1:8050
    python dashboard.py --port 9000

Read-only: it never places orders or changes bot state. Open to the local network
(phones on the same Wi-Fi); pass --host 127.0.0.1 to keep it to this PC.
Run it next to the bot (separate terminal); the page refreshes itself.
"""
import argparse
import hmac
import json
import os
import time
from http.cookies import SimpleCookie
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

from config import Config

HERE = os.path.dirname(os.path.abspath(__file__))
HTML_FILE = os.path.join(HERE, "dashboard.html")
_price_cache = {}  # raw symbol -> (time, price)


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return default if d is None else d


def read_meetings(path, limit=500):
    """Compact view of each council meeting (the raw log also holds full market/news inputs)."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
    except OSError:
        return out
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("type") == "scan_only":
            continue
        c = r.get("council") or {}
        j = c.get("judge") or {}
        out.append({
            "time": r.get("time"), "price": r.get("price"), "equity": r.get("equity"),
            "mode": r.get("mode"), "symbol": r.get("symbol"),
            "scanner": {k: _g(r, "scanner", k) for k in ("rank", "pairs_scanned")} | {
                "score": _g(r, "scanner", "this_pair", "score")} if r.get("scanner") else None,
            "judge_action": j.get("action"), "executed": _g(r, "executed", "action"),
            "confidence": j.get("confidence"), "winning_side": j.get("winning_side"),
            "size_pct": j.get("position_size_pct"), "stop_loss": j.get("stop_loss"),
            "leverage": _g(r, "executed", "leverage") or j.get("leverage"),
            "risk_pct": _g(r, "executed", "risk_pct") or j.get("risk_pct"),
            "take_profit": j.get("take_profit"),
            "reasoning": j.get("reasoning"), "what_would_change_my_mind": j.get("what_would_change_my_mind"),
            "proposed_action": j.get("proposed_action"),
            "second_look": {"confirm": _g(j, "second_look", "confirm"), "pre_mortem": _g(j, "second_look", "pre_mortem")}
                           if j.get("second_look") else None,
            "risk_note": r.get("risk_note"),
            "agents": {
                "technical": {"view": _g(c, "technical", "bias"), "score": _g(c, "technical", "score"),
                              "text": _g(c, "technical", "summary") or _g(c, "technical", "error")},
                "news": {"view": _g(c, "news", "sentiment"), "score": _g(c, "news", "score"),
                         "text": _g(c, "news", "summary") or _g(c, "news", "error")},
                "bull": {"view": "conviction", "score": _g(c, "bull", "conviction"),
                         "text": _g(c, "bull", "thesis") or _g(c, "bull", "error"),
                         "patterns": [p.get("pattern") for p in (_g(c, "bull", "bullish_patterns") or [])
                                      if isinstance(p, dict)]},
                "bear": {"view": _g(c, "bear", "recommendation"), "score": _g(c, "bear", "conviction"),
                         "text": _g(c, "bear", "thesis") or _g(c, "bear", "error"),
                         "patterns": [p.get("pattern") for p in (_g(c, "bear", "bearish_patterns") or [])
                                      if isinstance(p, dict)]},
            },
        })
    return out


def _entry_reason_from_log(meetings, opened_at):
    """Older positions did not store the Judge's reason: find the BUY meeting closest before open."""
    best = None
    for m in meetings:
        if m["executed"] == "BUY" and m["time"] and opened_at and m["time"] <= opened_at:
            best = m
    return best


def open_positions(state):
    """Open positions as a list (older state files held a single "position")."""
    if "positions" in state:
        return list(state.get("positions") or [])
    return [state["position"]] if state.get("position") else []


def build_orders(state, meetings):
    orders = []
    trades = list(state.get("trades") or [])
    opens = open_positions(state)
    for t in trades + opens:
        is_open = any(t is p for p in opens)
        short = t.get("side") == "short"
        reason = t.get("entry_reason")
        conf = t.get("entry_confidence")
        if not reason:
            m = _entry_reason_from_log(meetings, t.get("opened_at"))
            if m:
                reason, conf = m["reasoning"], conf or m["confidence"]
        orders.append({
            "time": t.get("opened_at"), "symbol": t.get("symbol"), "side": "SELL" if short else "BUY",
            "action": "open short" if short else "open long", "leverage": t.get("leverage"),
            "price": t.get("entry_price"),
            "qty": t.get("qty"), "value": t.get("cost"), "trigger": "Judge", "confidence": conf, "reason": reason,
            "size_pct": t.get("size_pct"), "stop_loss": t.get("stop_loss"), "take_profit": t.get("take_profit"),
            "is_open": is_open, "order_id": t.get("order_id"),
        })
        for a in t.get("adds_log") or []:
            orders.append({"time": a.get("time"), "symbol": t.get("symbol"), "side": "SELL" if short else "BUY",
                           "action": "add to short" if short else "add to long", "leverage": t.get("leverage"),
                           "price": a.get("price"), "qty": a.get("qty"), "value": a.get("cost"), "trigger": "Judge (scale in)",
                           "reason": a.get("reason"), "is_open": is_open, "order_id": a.get("order_id")})
        if not is_open:
            why = t.get("exit_reason") or ""
            trigger = ("Stop loss" if why.startswith("stop") else
                       "Take profit" if why.startswith("take") else
                       "Liquidation" if why.startswith("liquid") else "Judge")
            orders.append({
                "time": t.get("closed_at"), "symbol": t.get("symbol"), "side": "BUY" if short else "SELL",
                "action": "close short" if short else "close long", "leverage": t.get("leverage"),
                "price": t.get("exit_price"),
                "qty": t.get("qty"), "value": (t.get("cost") or 0) + (t.get("pnl") or 0), "trigger": trigger,
                "reason": t.get("exit_detail") or why, "pnl": t.get("pnl"), "pnl_pct": t.get("pnl_pct"),
                "order_id": t.get("exit_order_id"),
            })
    # newest first; a close is always after its open even within the same second
    orders.sort(key=lambda o: (o["time"] or "", o["action"].startswith("close")), reverse=True)
    return orders


def live_price(raw_symbol, futures=False):
    hit = _price_cache.get((raw_symbol, futures))
    if hit and time.time() - hit[0] < 10:
        return hit[1]
    price = None
    try:
        url = ("https://fapi.binance.com/fapi/v1/ticker/price" if futures
               else "https://api.binance.com/api/v3/ticker/price")
        r = requests.get(url, params={"symbol": raw_symbol}, timeout=5)
        price = float(r.json()["price"])
    except Exception:
        pass
    _price_cache[(raw_symbol, futures)] = (time.time(), price)
    return price


def build_payload(cfg):
    state = _read_json(cfg.state_file, {})
    meetings = read_meetings(cfg.decisions_file)
    trades = state.get("trades") or []
    opens = open_positions(state)

    positions = []
    for p in opens:
        last = next((m["price"] for m in reversed(meetings) if m["symbol"] == p["symbol"]), None)
        fut = "margin" in p
        raw = p["symbol"].split(":")[0].replace("/", "")
        px = live_price(raw, futures=fut) or last or p["entry_price"]
        d = -1 if p.get("side") == "short" else 1
        move_pct = d * (px / p["entry_price"] - 1) * 100
        if fut:
            value = max(p["margin"] + d * (px - p["entry_price"]) * p["qty"], 0.0)
            unreal = value - p["qty"] * px * cfg.futures_fee_rate - p["cost"]
        else:
            value = p["qty"] * px
            unreal = value * (1 - cfg.fee_rate) - p["cost"]
        # what the position makes at its target and at its stop, after the closing fee and the opening fee
        fr = cfg.futures_fee_rate if fut else cfg.fee_rate
        q, e = p["qty"], p["entry_price"]
        at = lambda exit_px: d * (exit_px - e) * q - (e + exit_px) * q * fr
        pnl_at_tp, pnl_at_stop = at(p["take_profit"]), at(p["stop_loss"])
        positions.append({**p, "side": p.get("side", "long"), "price": px, "value": value,
                          "risk_to_stop": max(-pnl_at_stop, 0.0), "pnl_at_stop": pnl_at_stop, "pnl_at_tp": pnl_at_tp,
                          "reward_risk": pnl_at_tp / -pnl_at_stop if pnl_at_stop < 0 else None,
                          "unrealized_pct": move_pct * (p.get("leverage") or 1),  # return on margin
                          "price_move_pct": move_pct, "unrealized": unreal})

    balance = state.get("paper_balance")
    if balance is not None:
        equity = balance + sum(p["value"] for p in positions)
    else:
        equity = meetings[-1].get("equity") if meetings else None
    exposure = sum(p["cost"] for p in positions) / equity * 100 if equity else None
    open_risk = sum(p["risk_to_stop"] for p in positions) / equity * 100 if equity else None
    live = _read_json(os.path.join(os.path.dirname(os.path.abspath(cfg.state_file)), "live.json"), {})
    equity_curve = [{"t": m["time"], "v": m["equity"]} for m in meetings if m.get("equity") is not None]

    wins = [t for t in trades if (t.get("pnl") or 0) > 0]
    label = (f"all {cfg.scan_quote} {'perpetuals' if cfg.is_futures else 'pairs'}" if cfg.scan_all else cfg.symbol)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "symbol": label, "scan_all": cfg.scan_all, "market_type": cfg.market_type,
        "leverage": cfg.leverage if cfg.is_futures else None,
        "leverage_range": [cfg.min_leverage, cfg.max_leverage] if cfg.is_futures and cfg.risk_based_sizing else None,
        "live": live, "equity_curve": equity_curve[-300:],
        "open_risk_pct": open_risk, "max_open_risk_pct": cfg.max_total_risk_pct * 100,
        "risk_per_trade_pct": cfg.risk_per_trade_pct * 100, "scan_minutes": cfg.scan_minutes,
        "daily_loss_limit_pct": cfg.daily_loss_limit_pct * 100, "grok": bool(cfg.xai_api_key),
        "cooldowns": {k: v for k, v in (state.get("cooldowns") or {}).items()
                      if v > time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())},
        "last_scan": state.get("last_scan"), "mode": cfg.mode, "quote": cfg.quote_asset,
        "unmanaged_symbols": state.get("unmanaged_symbols") or [],
        "price": None, "loop_minutes": cfg.loop_minutes,
        "start_balance": cfg.paper_start_balance if cfg.mode == "paper" else None,
        "equity": equity, "balance": balance, "exposure_pct": exposure,
        "max_positions": cfg.max_open_positions, "max_exposure_pct": cfg.max_total_exposure_pct * 100,
        "positions": positions,
        "daily": state.get("daily"),
        "stats": {
            "trades": len(trades), "wins": len(wins), "losses": len(trades) - len(wins),
            "realized_pnl": sum(t.get("pnl") or 0 for t in trades),
            "unrealized_pnl": sum(p["unrealized"] for p in positions),
            "best": max((t.get("pnl_pct") or 0 for t in trades), default=None),
            "worst": min((t.get("pnl_pct") or 0 for t in trades), default=None),
            "meetings": len(meetings),
        },
        "orders": build_orders(state, meetings),
        "meetings": meetings[::-1],
        "trades": trades,
    }


DENIED = """<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Council Desk</title><body style="background:#05070f;color:#a9b3d6;font:16px system-ui;display:grid;place-items:center;height:90vh">
<div style="text-align:center"><b style="color:#eef2ff">Access denied</b><br>Open the private link that contains your access key.</div></body>"""


class Handler(BaseHTTPRequestHandler):
    """Read-only. If DASHBOARD_TOKEN is set, every visitor except this PC itself needs the key:
    once via ?key=..., after which a cookie remembers it. Tunnel traffic (Cloudflare) always needs it."""
    cfg = None
    token = ""

    def _from_this_pc(self):
        forwarded = any(self.headers.get(h) for h in ("Cf-Connecting-Ip", "X-Forwarded-For", "Forwarded", "Cf-Ray"))
        return self.client_address[0] in ("127.0.0.1", "::1") and not forwarded

    def _authorized(self, query):
        if not self.token or self._from_this_pc():
            return True, None
        given = (query.get("key") or [""])[0]
        if given and hmac.compare_digest(given, self.token):
            return True, "set"
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        have = cookie["cd_key"].value if "cd_key" in cookie else ""
        return bool(have) and hmac.compare_digest(have, self.token), None

    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        path, query = url.path, parse_qs(url.query)
        ok, action = self._authorized(query)
        if not ok:
            self._send(401, DENIED, "text/html; charset=utf-8")
            return
        if action == "set":  # remember the key on this device, then drop it from the address bar
            secure = "; Secure" if (self.headers.get("X-Forwarded-Proto") == "https" or self.headers.get("Cf-Visitor")) else ""
            self.send_response(302)
            self.send_header("Set-Cookie", f"cd_key={self.token}; Max-Age=31536000; Path=/; HttpOnly; SameSite=Lax{secure}")
            self.send_header("Location", path or "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path in ("/", "/index.html"):
            with open(HTML_FILE, encoding="utf-8") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/data":
            self._send(200, json.dumps(build_payload(self.cfg), default=str), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def log_message(self, *args):  # keep the console quiet
        pass


def main():
    ap = argparse.ArgumentParser(description="Trading bot dashboard")
    ap.add_argument("--port", type=int, default=int(os.getenv("DASHBOARD_PORT", "8050")))
    # 0.0.0.0 lets other devices on the Wi-Fi (a phone) open it; --host 127.0.0.1 keeps it to this PC.
    ap.add_argument("--host", default=os.getenv("DASHBOARD_HOST", "0.0.0.0"))
    args = ap.parse_args()
    Handler.cfg = Config()
    Handler.token = os.getenv("DASHBOARD_TOKEN", "").strip()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dashboard on http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    if args.host == "0.0.0.0":
        try:
            import socket
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("192.168.1.1", 80))  # picks the Wi-Fi address; sends nothing
                print(f"On your phone (same Wi-Fi): http://{s.getsockname()[0]}:{args.port}", flush=True)
        except OSError:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
