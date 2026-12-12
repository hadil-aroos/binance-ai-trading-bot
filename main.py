"""Entry point: runs the 5-agent council on a schedule and manages the trade lifecycle.

    python main.py            # run forever (mode from .env, default paper)
    python main.py --once     # one council meeting, then exit
    python main.py --mode testnet
    python main.py --check-llm  # test the AI key / list models
    python main.py --scan       # rank all pairs (no AI calls), then exit
    python main.py --mode testnet --check-exchange   # read-only: balance, positions, open orders
    python main.py --test-notify / --telegram-chat-id
"""
import argparse
import dataclasses
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone

import breakout
from agents import run_council
from config import Config
from executor import OrderRejected, make_executor
from llm import check_llm, make_client
from market_data import build_market_report, make_data_exchange
from news import build_news_report
from notify import Notifier, find_chat_ids
from risk import RiskManager, return_correlation
from scanner import scan

LIVE_PHRASE = "I_UNDERSTAND_THE_RISKS"

# Agent text often contains characters (arrows, dashes) that crash a cp1252 Windows console.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def next_funding_time():
    """Next Binance perpetual funding settlement (00:00, 08:00, 16:00 UTC) as an ISO string."""
    now = datetime.now(timezone.utc)
    nxt = now.replace(minute=0, second=0, microsecond=0, hour=(now.hour // 8) * 8) + timedelta(hours=8)
    return nxt.isoformat(timespec="seconds")


NETWORK_RETRY_MINUTES = 5


def is_network_error(exc):
    """Internet / DNS / exchange-unreachable problems: worth a quick retry, not a full stack trace."""
    import ccxt
    import requests
    return isinstance(exc, (ccxt.NetworkError, requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError))


def log(msg):
    print(f"[{now_iso()}] {msg}", flush=True)


class AlreadyRunning(Exception):
    """Another copy of the bot is using the same state file."""


def lock_state(path):
    """Only one bot per state file: two copies would overwrite each other's trades (and, live, trade twice).
    Returns an open file that must be kept for as long as the bot runs. It is an operating-system lock, so it
    disappears with the process: a crash or power cut never leaves a stale lock behind."""
    f = open(os.path.abspath(path) + ".lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(1 << 20)   # lock a byte far past the text, so the process id below stays readable
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        info = f.read().strip()
        f.close()
        raise AlreadyRunning(info or "unknown process") from None
    f.seek(0)
    f.truncate()
    f.write(f"process {os.getpid()}, started {now_iso()}")
    f.flush()
    return f


def load_state(path):
    if os.path.exists(path):
        with open(path) as f:
            state = json.load(f)
    else:
        state = {"positions": [], "trades": [], "recent_decisions": [],
                 "daily": {"date": None, "realized_pnl": 0.0, "trades": 0, "start_equity": None}}
    # older state files held a single "position"
    if "positions" not in state:
        old = state.pop("position", None)
        state["positions"] = [old] if old else []
    state.pop("position", None)
    return state


def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, default=str)
    os.replace(tmp, path)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=str) + "\n")


class Bot:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.state = load_state(cfg.state_file)
        self.live_file = cfg.live_file
        self.live_state = {"phase": "starting", "since": now_iso()}
        self.data_ex = make_data_exchange(cfg)
        mechanical = cfg.strategy == "breakout"
        if mechanical:
            if cfg.mode != "paper":
                raise SystemExit("The breakout strategy is paper-only: it has not been proven on new data yet.")
            if not cfg.is_futures or cfg.timeframe != "1h":
                raise SystemExit("The breakout strategy needs MARKET_TYPE=futures and TIMEFRAME=1h (what was tested).")
        self.client = None if mechanical else make_client(cfg)
        # the Judge never falls back to the weakest model; if its models are unavailable it holds
        self.judge_client = (make_client(cfg, fallbacks=cfg.judge_fallback_models)
                             if cfg.llm_provider == "gemini" and not mechanical else self.client)
        self._base_client = self.client
        self.memo = {}  # still-valid analyst reports per pair, reused between meetings (saves AI quota)
        self.cycle_opens = 0
        self.risk = RiskManager(cfg)
        # exits run in their own thread; the lock keeps it and the council from editing state at once
        self.lock = threading.RLock()
        if cfg.mode not in ("paper", "testnet", "live"):
            raise SystemExit("MODE must be paper, testnet or live")
        if cfg.market_type not in ("spot", "futures"):
            raise SystemExit("MARKET_TYPE must be spot or futures")
        if cfg.mode == "live" and cfg.confirm_live != LIVE_PHRASE:
            raise SystemExit(f"Live mode is locked. Set CONFIRM_LIVE={LIVE_PHRASE} in .env to enable real-money trading.")
        if cfg.is_futures and not 1 <= cfg.leverage <= cfg.max_leverage:
            raise SystemExit(f"LEVERAGE={cfg.leverage} is outside 1..MAX_LEVERAGE={cfg.max_leverage}")
        self.executor = make_executor(cfg, self.state, self.data_ex)
        where = (f"scanning all liquid {cfg.scan_quote} pairs (top {cfg.council_candidates} to the council)"
                 if cfg.scan_all else cfg.symbol)
        lev = (f"{cfg.min_leverage}-{cfg.max_leverage}x per trade, risk {cfg.risk_per_trade_pct:.1%}/trade"
               if cfg.risk_based_sizing else f"{cfg.leverage}x")
        market = (f"FUTURES {lev} isolated, {'long+short' if cfg.allow_shorts else 'long only'}"
                  if cfg.is_futures else "SPOT long-only")
        how = (f"BREAKOUT strategy (no AI), {breakout.PAIRS} most liquid pairs, checked after every hourly candle"
               if mechanical else f"{where} | {cfg.timeframe} | council every {cfg.loop_minutes} min")
        log(f"Bot started | mode={cfg.mode} | {market} | {how} "
            f"| max {cfg.max_open_positions} positions, {cfg.max_total_exposure_pct:.0%} total exposure "
            + (f"| state: {cfg.state_file}" if mechanical else
               f"| AI: {cfg.llm_provider} ({cfg.analyst_model} / judge {cfg.judge_model})"))
        self.notify = Notifier(cfg, log)
        if cfg.mode != "paper":
            if not getattr(self.executor, "exchange_stops", False):
                log("WARNING: spot exits are enforced by the bot only (SPOT_EXCHANGE_STOPS=false: no stop orders "
                    "on Binance)")
            self.reconcile()
        self.notify.send(f"Bot started: {market}, {len(self.positions)} open position(s), "
                         + ("breakout strategy" if mechanical else f"council every {cfg.loop_minutes} min"))

    # ---------- live status for the dashboard (what the council is doing right now) ----------
    def live(self, phase=None, reset=False, **fields):
        if reset:
            keep = {k: self.live_state.get(k) for k in ("next_cycle", "next_scan")}
            self.live_state = {k: v for k, v in keep.items() if v}
        if phase:
            self.live_state.update(phase=phase, since=now_iso())
        self.live_state.update(fields)
        self.live_state["updated"] = now_iso()
        try:
            tmp = self.live_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.live_state, f, default=str)
            os.replace(tmp, self.live_file)
        except OSError:
            pass  # the dashboard is optional; never let it disturb trading

    # ---------- helpers ----------
    def for_symbol(self, symbol) -> Config:
        """Copy of the config for one pair (symbol, base/quote asset)."""
        return dataclasses.replace(self.cfg, symbol=symbol)

    @property
    def positions(self):
        return self.state["positions"]

    def position_for(self, symbol):
        return next((p for p in self.positions if p["symbol"] == symbol), None)

    def equity(self, prices=None):
        """Free quote balance + value of all open positions (live prices unless given in `prices`)."""
        prices = prices or {}
        total = self.executor.quote_balance()
        for p in self.positions:
            px = prices.get(p["symbol"])
            if px is None:
                px = self.executor.price(p["symbol"])
            total += self.executor.position_value(p, px)
        return total

    def roll_daily(self):
        today = datetime.now(timezone.utc).date().isoformat()
        with self.lock:
            if self.state["daily"]["date"] == today:
                return
            prev = self.state["daily"]
            if prev.get("date"):
                self.notify.send(f"Day {prev['date']} (UTC): {prev['trades']} trade(s) opened, realized "
                                 f"{prev['realized_pnl']:+.2f} {self.cfg.quote_asset}, {len(self.positions)} still open")
            self.state["daily"] = {"date": today, "realized_pnl": 0.0, "trades": 0,
                                   "start_equity": self.equity()}

    # ---------- trade lifecycle ----------
    def open_position(self, a, price, verdict=None, scfg=None, equity=None):
        verdict = verdict or {}
        scfg = scfg or self.cfg
        side = a.get("side", "long")
        equity = equity if equity is not None else self.equity()
        alloc = min(equity * a["size_pct"], self.executor.quote_balance() * 0.995)
        fill = self.executor.open(scfg.symbol, side, alloc, price, leverage=a.get("leverage"))
        extra = {}
        if self.cfg.is_futures:
            extra = {"margin": fill["margin"], "notional": fill["notional"], "leverage": fill["leverage"],
                     "liquidation_price": fill["liquidation_price"], "funding_paid": 0.0,
                     "next_funding": next_funding_time()}
        self.positions.append({
            "symbol": scfg.symbol, "side": side, "market_type": self.cfg.market_type,
            "qty": fill["qty"], "entry_price": fill["price"],
            "cost": fill["cost"], "stop_loss": a["stop_loss"], "take_profit": a["take_profit"], **extra,
            "opened_at": now_iso(), "mode": self.cfg.mode,
            "entry_confidence": a.get("confidence"), "size_pct": a.get("size_pct"),
            "risk_pct": a.get("risk_pct"),
            "entry_reason": str(verdict.get("reasoning", ""))[:2000],
            "entry_what_would_change_mind": str(verdict.get("what_would_change_my_mind", ""))[:500],
            "order_id": fill.get("order_id"),
            # for automatic trade management (BREAKEVEN_R / TRAIL_ATR / MAX_HOLD_HOURS)
            "initial_stop": a["stop_loss"], "entry_atr_pct": a.get("atr_pct"), "best_price": fill["price"],
            "trail_atr": a.get("trail_atr"),   # set by a strategy with its own trailing stop, else TRAIL_ATR
        })
        pos = self.positions[-1]
        self.state["daily"]["trades"] += 1
        lev = (f", {fill['leverage']}x, notional {fill['notional']:.2f}, liq {fill['liquidation_price']:.6g}"
               if self.cfg.is_futures else "")
        msg = (f"OPENED {side.upper()} {scfg.symbol} {fill['qty']:.8g} {scfg.base_asset} @ {fill['price']:.6g} "
               f"({'margin' if self.cfg.is_futures else 'cost'} {fill['cost']:.2f} {scfg.quote_asset}, "
               f"{a['size_pct']:.1%} of equity{lev}"
               f"{', risk ' + format(a['risk_pct'], '.2%') if a.get('risk_pct') else ''}) "
               f"SL {a['stop_loss']} TP {a['take_profit']}")
        log(msg)
        save_state(self.cfg.state_file, self.state)
        if getattr(self.executor, "exchange_stops", False):
            try:
                self.executor.protect(pos)
                log(f"  exchange orders placed: stop #{pos.get('sl_order_id')}, target #{pos.get('tp_order_id')}")
            except Exception as exc:
                # never keep an unprotected leveraged position: close it straight away
                why = f"{type(exc).__name__}: {exc}"
                log(f"CRITICAL: could not place stop/target orders for {scfg.symbol} ({why}) - closing it now")
                self.notify.send(f"CRITICAL: stop/target orders failed for {scfg.symbol}, closing it. {why[:300]}",
                                 wait=True)
                try:
                    self.executor.cancel_protection(pos)
                except Exception:
                    pass
                self.close_position(pos, price, "emergency close", f"protective orders failed: {why}")
                return
        self.notify.send(msg.replace("OPENED", "Opened") + f"\nWhy: {str(verdict.get('reasoning', ''))[:500]}")

    def trade_journal(self, n=8):
        """The desk's recent closed trades, so the Judge can learn from what worked and what did not."""
        out = []
        for t in self.state["trades"][-n:]:
            try:
                held = (datetime.fromisoformat(t["closed_at"]) - datetime.fromisoformat(t["opened_at"])).total_seconds() / 60
            except (KeyError, ValueError):
                held = None
            out.append({"symbol": t["symbol"], "side": t.get("side", "long"), "leverage": t.get("leverage"),
                        "entry": t["entry_price"], "exit": t.get("exit_price"), "result": t.get("exit_reason"),
                        "pnl_pct_of_margin": t.get("pnl_pct"), "held_minutes": round(held) if held is not None else None,
                        "why_opened": str(t.get("entry_reason", ""))[:200]})
        return out

    def add_to_position(self, pos, a, price, verdict=None):
        """Scale in: more size at a better price, stop unchanged (the RiskManager sized it)."""
        fill = self.executor.add(pos, a["qty"], price)
        old_qty, old_entry = pos["qty"], pos["entry_price"]
        new_qty = old_qty + fill["qty"]
        pos["entry_price"] = (old_entry * old_qty + fill["price"] * fill["qty"]) / new_qty
        pos["qty"] = new_qty
        pos["cost"] = (pos.get("cost") or 0) + fill["cost"]
        if self.cfg.is_futures:
            from executor import liquidation_price
            pos["margin"] = (pos.get("margin") or 0) + fill["margin"]
            pos["notional"] = pos["qty"] * pos["entry_price"]
            pos["liquidation_price"] = liquidation_price(pos["entry_price"], pos["qty"], pos["margin"], pos["notional"],
                                                         pos.get("side"), self.cfg.maintenance_margin_rate)
        pos["adds"] = pos.get("adds", 0) + 1
        pos.setdefault("adds_log", []).append({"time": now_iso(), "price": fill["price"], "qty": fill["qty"],
                                               "cost": fill["cost"], "reason": str((verdict or {}).get("reasoning", ""))[:600],
                                               "order_id": fill.get("order_id")})
        pos["risk_pct"] = a.get("risk_pct")
        msg = (f"ADDED to {pos.get('side', 'long').upper()} {pos['symbol']}: +{fill['qty']:.8g} @ {fill['price']:.6g}, "
               f"average entry {old_entry:.6g} -> {pos['entry_price']:.6g}, stop unchanged {pos['stop_loss']}")
        log(msg)
        save_state(self.cfg.state_file, self.state)
        if getattr(self.executor, "exchange_stops", False):
            try:
                self.executor.resize_protection(pos)
            except Exception as exc:  # never leave the larger position without exchange-side protection
                why = f"{type(exc).__name__}: {exc}"
                log(f"CRITICAL: could not resize stop/target orders after the add ({why}) - closing the position")
                self.notify.send(f"CRITICAL: stop/target resize failed after adding to {pos['symbol']}, closing it.", wait=True)
                self.close_position(pos, price, "emergency close", f"protective orders failed after add: {why}")
                return
        self.notify.send(msg.replace("ADDED", "Added"))

    def close_position(self, pos, price, reason, detail=""):
        fill = self.executor.close(pos, price)
        if fill.get("already_closed"):  # Binance's own stop/target order (or liquidation) closed it first
            done = fill["already_closed"]
            reason = ({"stop loss": "stop loss hit", "take profit": "take profit hit"}.get(done)
                      or (reason if "exchange" in reason else "closed on exchange"))
            detail = (detail + "; " if detail else "") + "filled by the order on Binance"
        pnl = fill["proceeds"] - pos["cost"]
        trade = {**pos, "exit_price": fill["price"], "closed_at": now_iso(), "exit_reason": reason,
                 "exit_detail": detail[:2000], "exit_order_id": fill.get("order_id"),
                 "pnl": round(pnl, 4), "pnl_pct": round(pnl / pos["cost"] * 100, 3)}
        self.state["trades"].append(trade)
        self.state["daily"]["realized_pnl"] += pnl
        self.state["loss_streak"] = (self.state.get("loss_streak") or 0) + 1 if pnl < 0 else 0
        if pnl < 0 and self.cfg.cooldown_hours > 0:  # no revenge re-entry on the same pair
            until = datetime.now(timezone.utc) + timedelta(hours=self.cfg.cooldown_hours)
            self.state.setdefault("cooldowns", {})[pos["symbol"]] = until.isoformat(timespec="seconds")
        self.positions.remove(pos)
        msg = (f"CLOSED {pos.get('side', 'long').upper()} {pos['symbol']} @ {fill['price']:.6g} | reason: {reason} | "
               f"PnL {pnl:+.2f} {self.cfg.quote_asset} ({trade['pnl_pct']:+.2f}%)")
        log(msg)
        self.notify.send(msg.replace("CLOSED", "Closed"))

    def check_exits(self):
        with self.lock:
            self._check_exits()

    def _check_exits(self):
        changed = self._sync_with_exchange()
        changed |= self._reprotect_spot()
        for pos in list(self.positions):
            try:
                price = self.executor.price(pos["symbol"])
            except Exception as exc:
                log(f"price check failed for {pos['symbol']}: {exc}")
                continue
            short = pos.get("side") == "short"
            liq = pos.get("liquidation_price")
            if liq and (price >= liq if short else price <= liq):
                self.close_position(pos, price, "liquidated", f"price {price} reached liquidation {liq:.6g}")
                changed = True
            elif price >= pos["stop_loss"] if short else price <= pos["stop_loss"]:
                self.close_position(pos, price, "stop loss hit",
                                    f"price {price} {'>=' if short else '<='} stop {pos['stop_loss']}")
                changed = True
            elif price <= pos["take_profit"] if short else price >= pos["take_profit"]:
                self.close_position(pos, price, "take profit hit",
                                    f"price {price} {'<=' if short else '>='} target {pos['take_profit']}")
                changed = True
            elif self._time_stop_due(pos):
                self.close_position(pos, price, "time stop",
                                    f"open longer than MAX_HOLD_HOURS={self.cfg.max_hold_hours:g}")
                changed = True
            else:
                if self.cfg.is_futures and pos.get("next_funding") and now_iso() >= pos["next_funding"]:
                    changed |= self.settle_funding(pos, price)
                if pos in self.positions:
                    changed |= self._manage_stop(pos, price)
        if changed:
            save_state(self.cfg.state_file, self.state)

    def _time_stop_due(self, pos):
        if self.cfg.max_hold_hours <= 0:
            return False
        try:
            opened = datetime.fromisoformat(pos["opened_at"])
        except (KeyError, ValueError):
            return False
        return (datetime.now(timezone.utc) - opened).total_seconds() >= self.cfg.max_hold_hours * 3600

    def _manage_stop(self, pos, price):
        """BREAKEVEN_R / TRAIL_ATR: tighten the stop in the trade's favour (never loosen it).
        Positions that were scaled into (ADD) keep their stop unchanged, as the ADD rules require."""
        cfg = self.cfg
        trail_atr = pos.get("trail_atr") or cfg.trail_atr
        if not (cfg.breakeven_r > 0 or trail_atr > 0) or pos.get("adds"):
            return False
        d = -1 if pos.get("side") == "short" else 1
        entry, stop = pos["entry_price"], pos["stop_loss"]
        risk = abs(entry - pos.get("initial_stop", stop))
        best = pos.get("best_price", entry)
        best = max(best, price) if d == 1 else min(best, price)
        moved = best != pos.get("best_price")
        pos["best_price"] = best
        target = stop
        if cfg.breakeven_r > 0 and risk > 0 and (best - entry) * d >= cfg.breakeven_r * risk:
            be = entry * (1 + d * 2 * cfg.trade_fee_rate)   # entry + both fees: a stop-out is ~0, not a loss
            if (be - target) * d > 0:
                target = be
        atr_pct = pos.get("entry_atr_pct")
        if trail_atr > 0 and atr_pct:
            trail = best - d * trail_atr * entry * atr_pct / 100
            # only move in steps of >= 0.25 ATR, so Binance orders are not replaced on every tick
            if (trail - target) * d > max(entry * atr_pct / 100 * 0.25, 0):
                target = trail
        if (target - stop) * d <= 0 or (price - target) * d <= 0:
            return moved
        target = float(f"{target:.8g}")
        old = stop
        if getattr(self.executor, "exchange_stops", False):
            try:
                self.executor.update_protection(pos, target, pos["take_profit"])
            except Exception as exc:
                log(f"{pos['symbol']}: could not move the stop on Binance ({type(exc).__name__}: {exc}); old stop kept")
                return moved
            if pos["stop_loss"] != target:
                return True   # the old order filled meanwhile (spot OCO); the exchange sync records the close
        pos["stop_loss"] = target
        why = "trailing" if trail_atr > 0 and target != entry * (1 + d * 2 * cfg.trade_fee_rate) else "breakeven"
        log(f"STOP MOVED ({why}) {pos['symbol']}: {old:.6g} -> {target:.6g} (price {price:.6g})")
        return True

    def _spot_stops(self):
        """Live spot with OCO stop/target orders on Binance (the executor can tell if an OCO sold a position)."""
        return (self.cfg.mode != "paper" and getattr(self.executor, "exchange_stops", False)
                and hasattr(self.executor, "closed_by_exchange"))

    def _reprotect_spot(self):
        """Spot: a position whose OCO is missing (re-place failed after a stop move) gets one again."""
        if not self._spot_stops():
            return False
        changed = False
        for pos in self.positions:
            if pos.get("oco_id"):
                continue
            try:
                for n in self.executor.ensure_protection(pos):
                    log(f"{pos['symbol']}: {n}")
                changed = True
            except Exception as exc:
                self.notify.send(f"{pos['symbol']}: no stop/target order on Binance ({type(exc).__name__}); "
                                 "the bot is enforcing them itself", key=f"oco-{pos['symbol']}", every_seconds=1800)
        return changed

    def _sync_with_exchange(self):
        """Live: a position gone from Binance was closed by its stop/target order (or liquidated)."""
        if self.cfg.mode == "paper" or not getattr(self.executor, "exchange_stops", False) or not self.positions:
            return False
        if self._spot_stops():  # spot: coins stay in the wallet, so ask each position's OCO whether it sold
            changed = False
            for pos in list(self.positions):
                try:
                    sold = self.executor.closed_by_exchange(pos)
                except Exception as exc:
                    log(f"exchange order check failed for {pos['symbol']}: {type(exc).__name__}: {exc}")
                    continue
                if sold:
                    self.close_position(pos, pos["stop_loss"], "closed on exchange")
                    changed = True
            return changed
        try:
            held = {p["symbol"] for p in self.executor.exchange_positions()}
        except Exception as exc:
            log(f"exchange position check failed: {type(exc).__name__}: {exc}")
            self.notify.send(f"Cannot read positions from Binance: {type(exc).__name__}", key="sync", every_seconds=1800)
            return False
        changed = False
        for pos in [p for p in self.positions if p["symbol"] not in held]:
            try:
                price = self.executor.price(pos["symbol"])
            except Exception:
                price = pos["stop_loss"]
            self.close_position(pos, price, "closed on exchange")
            changed = True
        return changed

    def reconcile(self):
        """At startup (testnet/live): compare state.json with Binance, fix or flag every difference."""
        ex = self.executor
        try:
            live = {p["symbol"]: p for p in ex.exchange_positions()}
        except Exception as exc:
            msg = f"RECONCILE FAILED: cannot read Binance positions ({type(exc).__name__}: {exc})"
            log(msg)
            self.notify.send(msg[:500], wait=True)
            return
        alerts = []
        with self.lock:
            for pos in list(self.positions):
                if self._spot_stops():  # spot: the OCO may have sold it while the bot was down (dust may remain)
                    try:
                        sold = ex.closed_by_exchange(pos)
                    except Exception:
                        sold = False
                    if sold:
                        live.pop(pos["symbol"], None)
                        self.close_position(pos, pos["stop_loss"], "closed on exchange while the bot was down")
                        alerts.append(f"{pos['symbol']}: sold by its stop/target order while the bot was down")
                        continue
                lp = live.pop(pos["symbol"], None)
                if lp is None:
                    price = ex.price(pos["symbol"])
                    self.close_position(pos, price, "closed on exchange while the bot was down")
                    alerts.append(f"{pos['symbol']}: no longer open on Binance - recorded as closed")
                    continue
                if lp.get("side") and lp["side"] != pos.get("side", "long"):
                    alerts.append(f"{pos['symbol']}: Binance shows {lp['side']} but state says {pos.get('side')} - CHECK BY HAND")
                if pos["qty"] and abs(lp["qty"] - pos["qty"]) / pos["qty"] > 0.005:
                    alerts.append(f"{pos['symbol']}: quantity {pos['qty']:.8g} -> {lp['qty']:.8g} (taken from Binance)")
                    pos["qty"] = lp["qty"]
                if getattr(ex, "exchange_stops", False):
                    try:
                        alerts += [f"{pos['symbol']}: {n}" for n in ex.ensure_protection(pos)]
                    except Exception as exc:
                        alerts.append(f"{pos['symbol']}: could not verify stop/target orders ({type(exc).__name__}) - "
                                      f"the bot still enforces them itself")
            # anything else on Binance was not opened by the bot: leave it alone, never trade that pair
            self.state["unmanaged_symbols"] = sorted(live)
            save_state(self.cfg.state_file, self.state)
        if live:
            alerts.append("not opened by the bot, left alone and blocked for new trades: " + ", ".join(sorted(live)))
        for a in alerts:
            log("RECONCILE: " + a)
        if alerts:
            self.notify.send("Startup check:\n- " + "\n- ".join(alerts), wait=True)
        else:
            log(f"RECONCILE: {len(self.positions)} position(s) match Binance")

    def settle_funding(self, pos, price):
        """Perpetual futures funding (every 8h): longs pay shorts when the rate is positive."""
        try:
            rate = self.executor.funding_rate(pos["symbol"])
        except Exception as exc:
            log(f"funding rate unavailable for {pos['symbol']}: {exc}")
            rate = 0.0
        paid = self.executor.apply_funding(pos, rate, price)
        pos["next_funding"] = next_funding_time()
        log(f"FUNDING {pos['symbol']} {pos.get('side')}: rate {rate:+.4%} -> "
            f"{'paid' if paid > 0 else 'received'} {abs(paid):.4f} {self.cfg.quote_asset}")
        return True

    # ---------- choosing what to debate ----------
    def entries_blocked(self):
        """Why no NEW position can open right now (then new pairs are not debated: saves AI calls)."""
        cfg, daily = self.cfg, self.state["daily"]
        halted = self.state.get("halted")
        if halted:
            return (f"drawdown limit hit ({halted.get('drawdown_pct')}% below the peak), new trades paused until "
                    "you restart with --resume")
        if daily.get("trades", 0) >= cfg.max_trades_per_day:
            return "max trades per day reached"
        start = daily.get("start_equity")
        if start and daily.get("realized_pnl", 0) <= -cfg.daily_loss_limit_pct * start:
            return "daily loss limit hit, new trades paused until 00:00 UTC"
        if cfg.is_futures and cfg.risk_based_sizing and self.positions:
            from risk import MIN_RISK, open_risk_pct
            try:
                if open_risk_pct(self.positions, self.equity(), cfg.trade_fee_rate) > cfg.max_total_risk_pct - MIN_RISK:
                    return "open risk at its maximum"
            except Exception:
                pass
        return None

    def check_drawdown(self, equity=None):
        """Track the equity peak; past MAX_DRAWDOWN_PCT below it, pause NEW trades (circuit breaker)."""
        cfg = self.cfg
        equity = self.equity() if equity is None else equity
        with self.lock:
            peak = max(self.state.get("peak_equity") or equity, equity)
            self.state["peak_equity"] = round(peak, 6)
            if cfg.max_drawdown_pct <= 0 or self.state.get("halted") or peak <= 0:
                return
            dd = 1 - equity / peak
            if dd < cfg.max_drawdown_pct:
                return
            self.state["halted"] = {"time": now_iso(), "equity": round(equity, 4), "peak": round(peak, 4),
                                    "drawdown_pct": round(dd * 100, 2)}
            save_state(cfg.state_file, self.state)
        msg = (f"DRAWDOWN LIMIT: equity {equity:.2f} is {dd:.1%} below its peak {peak:.2f} "
               f"(limit {cfg.max_drawdown_pct:.0%}). New trades are paused; open positions keep their stops. "
               "Review what happened, then restart with: python main.py --resume")
        log(msg)
        self.notify.send(msg, wait=True)

    def resume(self):
        """--resume: lift the drawdown pause and measure the next drawdown from the current equity."""
        equity = self.equity()
        with self.lock:
            was = self.state.pop("halted", None)
            self.state["peak_equity"] = round(equity, 6)
            save_state(self.cfg.state_file, self.state)
        log(f"RESUMED: drawdown pause {'lifted' if was else 'was not active'}; peak reset to {equity:.2f}")

    def market_regime(self):
        """MARKET_FILTER: the market leader's higher-timeframe trend ('up'/'down'/'mixed'), cached 15 min."""
        cfg = self.cfg
        cached = getattr(self, "_regime", None)
        if cached and time.time() - cached[0] < 900:
            return cached[1]
        from market_data import add_indicators, fetch_ohlcv
        from scanner import market_regime
        try:
            sym = cfg.symbol_for(cfg.market_filter_symbol)
            htf = add_indicators(fetch_ohlcv(self.data_ex, sym, cfg.higher_timeframe, limit=300)).iloc[:-1]
            regime = market_regime(htf)
        except Exception as exc:
            log(f"market filter: could not read {cfg.market_filter_symbol} ({type(exc).__name__}); filter skipped")
            return None
        self._regime = (time.time(), regime)
        return regime

    def _worth_debating(self, row):
        """Skip pairs cooling down after a loss, and pairs debated recently unless the setup changed."""
        cfg, sym = self.cfg, row["symbol"]
        until = (self.state.get("cooldowns") or {}).get(sym)
        if until and until > now_iso():
            return False
        last = (self.state.get("debated") or {}).get(sym)
        if not last:
            return True
        age_min = (time.time() - datetime.fromisoformat(last["time"]).timestamp()) / 60
        if age_min >= cfg.redebate_minutes:
            return True
        changed = row.get("direction") != last.get("direction")
        jumped = last.get("score") is not None and row["score"] - last["score"] >= cfg.redebate_score_jump
        return changed or jumped

    def pick_targets(self, review=True):
        """[(symbol, scan_row or None)] for the council, plus the full ranking (or None).

        review=True (full cycle): every open position is reviewed (the Judge may close it or trail its
        stop) and free slots are filled from the scanner's best pairs. review=False (quick scan between
        cycles): only NEW opportunities, skipping pairs debated recently or cooling down after a loss."""
        cfg = self.cfg
        targets = [(p["symbol"], None) for p in self.positions] if review else []
        free_slots = cfg.max_open_positions - len(self.positions)
        if free_slots <= 0:
            return targets, None
        blocked = self.entries_blocked()
        if blocked:
            log(f"No new pairs debated: {blocked}" + (" (open positions still reviewed)" if targets else ""))
            return targets, None
        if not cfg.scan_all:
            sym = cfg.symbol_for(cfg.symbol)
            if not self.position_for(sym):
                targets.append((sym, None))
            return targets, None
        self.live("scanning", reset=True, quick=not review)
        ranked = scan(self.data_ex, cfg, log=log)
        has = getattr(self.executor, "has_symbol", None)
        if has:  # testnet lists far fewer pairs
            ranked = [r for r in ranked if has(r["symbol"])]
        self.state["last_scan"] = {"time": now_iso(), "top": ranked[:15]}
        held = {p["symbol"] for p in self.positions}
        # a direction that already has its maximum open positions cannot trade: don't spend AI calls on it
        full = {side for side in ("long", "short")
                if sum(1 for p in self.positions if p.get("side", "long") == side) >= cfg.max_same_direction}
        if full:
            log(f"Skipping new {' and '.join(sorted(full))} candidates: max {cfg.max_same_direction} per direction open")
        if cfg.market_filter:  # don't spend AI calls on a direction the market filter would refuse
            regime = self.market_regime()
            against = {"down": "long", "up": "short"}.get(regime)
            if against and against not in full:
                full = full | {against}
                log(f"Skipping new {against} candidates: market filter ({cfg.market_filter_symbol} "
                    f"{cfg.higher_timeframe} trend is {regime})")
        good = [r for r in ranked if r["score"] >= cfg.scan_min_score and r["symbol"] not in held
                and r.get("direction", "long") not in full and self._worth_debating(r)]
        per_run = cfg.council_candidates if review else cfg.scan_candidates
        targets += [(r["symbol"], r) for r in good[:min(per_run, free_slots)]]
        return targets, ranked

    # ---------- the council ----------
    def run_cycle(self, review=True):
        cfg = self.cfg
        self.roll_daily()
        self.check_drawdown()
        if review:
            with self.lock:
                self.state["last_cycle"] = now_iso()
        targets, ranked = self.pick_targets(review)
        if not targets and not review:
            if ranked is not None:
                log("Quick scan: no new opportunity worth a council meeting")
                with self.lock:
                    save_state(cfg.state_file, self.state)
            return
        if not targets:
            best = ranked[0] if ranked else None
            msg = (f"No pair scored >= {cfg.scan_min_score} (best: "
                   f"{best['symbol']} {best['score']:+.1f}) - council skipped, no AI calls used" if best
                   else "Scanner found no tradable pairs - council skipped")
            log(msg)
            append_jsonl(cfg.decisions_file, {"time": now_iso(), "type": "scan_only", "mode": cfg.mode,
                                              "equity": round(self.equity(), 4), "note": msg,
                                              "scan": (ranked or [])[:15]})
            with self.lock:
                save_state(cfg.state_file, self.state)
            return
        self.network_failed = False
        self.cycle_opens = 0
        for symbol, scan_row in targets:
            try:
                if self.meet(self.for_symbol(symbol), scan_row, ranked) == "SKIPPED":
                    break  # the other pairs would be skipped for the same reason
            except Exception as exc:  # one pair failing must not stop the others
                if is_network_error(exc):
                    self.network_failed = True
                    log(f"NETWORK: meeting on {symbol} skipped, Binance or the internet is unreachable "
                        f"({type(exc).__name__}); retrying in {NETWORK_RETRY_MINUTES} min")
                else:
                    log(f"ERROR in meeting on {symbol}:\n" + traceback.format_exc())

    def ai_resting(self):
        """Unix time until which every AI provider (analysts' or Judge's chain) rests, else None."""
        judge_client = self.judge_client if self.client is self._base_client else self.client
        for c in (self.client, judge_client):
            until = getattr(c, "resting_until", lambda: None)()
            if until:
                return until
        return None

    def correlated_open(self, scfg, side):
        """MAX_CORRELATED: how many open same-side positions move with this pair (30 days of hourly returns).
        None when it cannot be measured (the rule then does not block)."""
        same = [p for p in self.positions if p.get("side", "long") == side and p["symbol"] != scfg.symbol]
        if not same:
            return 0
        try:
            closes = lambda s: [r[4] for r in self.data_ex.fetch_ohlcv(s, "1h", limit=720)]
            mine, n = closes(scfg.symbol), 0
            for p in same:
                c = return_correlation(mine, closes(p["symbol"]))
                if c is not None and c > self.cfg.correlation_threshold:
                    n += 1
            return n
        except Exception as exc:
            log(f"correlation check failed for {scfg.symbol}: {type(exc).__name__}: {exc}")
            return None

    def meet(self, scfg, scan_row=None, ranked=None):
        wake = self.ai_resting()
        if wake:  # every provider just hit its quota: a meeting now would only be a pile of failed calls
            log(f"AI QUOTA: every AI provider is resting until {datetime.fromtimestamp(wake).strftime('%H:%M')}; "
                f"meeting on {scfg.symbol} skipped (retried at the next scan; exits are still watched)")
            return "SKIPPED"
        log(f"Council meeting on {scfg.symbol}: gathering market data and news...")
        held = self.position_for(scfg.symbol)
        self.live("gathering", reset=True, symbol=scfg.symbol,
                  purpose="review" if held else "new opportunity",
                  direction=(scan_row or {}).get("direction") or (held or {}).get("side"),
                  scan_score=(scan_row or {}).get("score"))
        market = build_market_report(self.data_ex, scfg)
        if self.cfg.market_filter:
            market["market_regime"] = self.market_regime()
        if self.cfg.max_correlated > 0 and not held:
            market["correlated_open"] = self.correlated_open(scfg, (scan_row or {}).get("direction") or "long")
        news = build_news_report(scfg)
        price = self.executor.price(scfg.symbol)

        pos = self.position_for(scfg.symbol)
        equity = self.equity({scfg.symbol: price})
        others = [{"symbol": p["symbol"], "side": p.get("side", "long"), "leverage": p.get("leverage"),
                   "cost": round(p["cost"], 2)} for p in self.positions if p is not pos]
        context = {
            "open_position": ({**pos, "unrealized_pnl_pct": round(
                (-1 if pos.get("side") == "short" else 1) * (price / pos["entry_price"] - 1) * 100
                * (pos.get("leverage") or 1), 3)} if pos else None),
            "account": {"quote_asset": scfg.quote_asset, "free_quote_balance": round(self.executor.quote_balance(), 2),
                        "equity": round(equity, 2), "today": self.state["daily"],
                        "other_open_positions": others},
            "risk_rules": scfg.risk_rules(),
            "recent_decisions": self.state["recent_decisions"][-5:],
            "trade_journal": self.trade_journal(),
        }
        if scan_row:
            context["scanner"] = {
                "note": "Rule-based pre-ranking of all liquid pairs. It only chose which pair to debate; "
                        "it is not evidence on its own.",
                "this_pair": {k: scan_row.get(k) for k in ("symbol", "direction", "score", "reasons",
                                                            "change_24h_pct")},
                "rank": next((i + 1 for i, r in enumerate(ranked or []) if r["symbol"] == scfg.symbol), None),
                "pairs_scanned": len(ranked or []),
            }
        context["position"] = context["open_position"]

        self.live(price=market.get("price"))
        # if the AI client was swapped (tests, provider change), the Judge follows it
        judge_client = self.judge_client if self.client is self._base_client else self.client
        council = run_council(self.client, scfg, market, news, context, judge_client=judge_client,
                              on_phase=lambda ph, **parts: self.live(ph, **parts), memo=self.memo)
        verdict = council["judge"]
        with self.lock:
            return self._apply(scfg, council, verdict, market, news, context)

    def _apply(self, scfg, council, verdict, market, news, context):
        price = self.executor.price(scfg.symbol)  # the council takes a while; validate against a fresh price
        equity = self.equity({scfg.symbol: price})
        pos = self.position_for(scfg.symbol)      # the exit thread may have closed it during the meeting
        approved, note = self.risk.check(verdict, price, self.state, equity, symbol=scfg.symbol, council=council,
                                         market=market)
        if approved["action"] in ("BUY", "SHORT") and self.cycle_opens >= self.cfg.max_new_per_cycle:
            approved, note = {"action": "HOLD"}, (f"{approved['action']} rejected: already opened "
                                                  f"{self.cycle_opens} new position(s) this cycle (max {self.cfg.max_new_per_cycle})")

        self.print_council(scfg.symbol, council, note)
        j = council.get("judge") or {}
        self.live("decided", judge={"action": j.get("action"), "confidence": j.get("confidence"),
                                    "winning_side": j.get("winning_side"), "reasoning": str(j.get("reasoning", ""))[:400],
                                    "leverage": j.get("leverage"), "risk_pct": j.get("risk_pct")},
                  executed=approved["action"], risk_note=note)

        if approved["action"] == "ADD":
            try:
                self.add_to_position(pos, approved, price, verdict)
            except OrderRejected as exc:
                note += f" | add not placed: {exc}"
                approved = {"action": "HOLD"}
        elif approved["action"] in ("BUY", "SHORT"):
            ind = (market.get("indicators") or {}).get(scfg.timeframe) or {}
            approved = {**approved, "atr_pct": ind.get("atr_pct")}
            try:
                self.open_position(approved, price, verdict, scfg, equity)
                self.cycle_opens += 1
            except OrderRejected as exc:  # Binance would refuse it (size rules): nothing was sent
                note += f" | order not placed: {exc}"
                log(f"  order not placed for {scfg.symbol}: {exc}")
                approved = {"action": "HOLD"}
        elif approved["action"] == "CLOSE":
            self.close_position(pos, price, "Judge closed", str(verdict.get("reasoning", "")))
        elif approved["action"] == "ADJUST_STOP":
            if getattr(self.executor, "exchange_stops", False):
                try:
                    self.executor.update_protection(pos, approved["stop_loss"], approved["take_profit"])
                except Exception as exc:
                    note += f" | exchange order update failed, old stop/target kept: {type(exc).__name__}: {exc}"[:400]
                    self.notify.send(f"{scfg.symbol}: could not move stop/target on Binance ({type(exc).__name__})")
            else:
                pos["stop_loss"] = approved["stop_loss"]
                pos["take_profit"] = approved["take_profit"]

        self.state["recent_decisions"].append({
            "time": now_iso(), "symbol": scfg.symbol, "price": price, "judge_action": verdict.get("action"),
            "executed": approved["action"], "confidence": verdict.get("confidence"),
            "winning_side": verdict.get("winning_side"), "note": note,
        })
        self.state["recent_decisions"] = self.state["recent_decisions"][-20:]
        row = (context.get("scanner") or {}).get("this_pair")
        judge_failed = str(verdict.get("reasoning", "")).startswith("Judge failed")
        if row and not judge_failed:  # only real new-opportunity debates count (a failed Judge is retried soon)
            self.state.setdefault("debated", {})[scfg.symbol] = {
                "time": now_iso(), "score": row.get("score"), "direction": row.get("direction"),
                "judge": verdict.get("action"), "executed": approved["action"]}
        append_jsonl(scfg.decisions_file, {"time": now_iso(), "price": price, "mode": scfg.mode,
                                           "symbol": scfg.symbol, "equity": round(self.equity(), 4),
                                           "scanner": context.get("scanner"), "market": market, "news": news,
                                           "council": council, "risk_note": note, "executed": approved})
        save_state(scfg.state_file, self.state)
        return approved["action"]

    def print_council(self, symbol, c, note):
        def g(d, k, default="?"):
            return d.get(k, default) if isinstance(d, dict) else default
        print("\n" + "=" * 72)
        print(f" PAIR      : {symbol}")
        print(f" TECHNICAL : {g(c['technical'], 'bias')} ({g(c['technical'], 'score')}) - {g(c['technical'], 'summary', g(c['technical'], 'error'))}")
        print(f" NEWS      : {g(c['news'], 'sentiment')} ({g(c['news'], 'score')}) - {g(c['news'], 'summary', g(c['news'], 'error'))}")
        print(f" BULL      : conviction {g(c['bull'], 'conviction')} - {g(c['bull'], 'thesis', g(c['bull'], 'error'))}")
        print(f" BEAR      : conviction {g(c['bear'], 'conviction')} - {g(c['bear'], 'thesis', g(c['bear'], 'error'))}")
        j = c["judge"]
        print(f" JUDGE     : {g(j, 'action')} | confidence {g(j, 'confidence')} | winner {g(j, 'winning_side')}")
        print(f"             {g(j, 'reasoning')}")
        print(f" RISK      : {note}")
        print(" MODELS    : " + " | ".join(
            f"{k} {'reused' if g(c[k], '_reused', False) else g(c[k], '_model', 'failed')} {g(c[k], '_seconds', '?')}s"
            for k in ("technical", "news", "bull", "bear", "judge")))
        print("=" * 72 + "\n", flush=True)

    def _exit_watcher(self):
        """Stop-loss / take-profit / liquidation / funding every CHECK_SECONDS, even mid-meeting."""
        while not self._stop.is_set():
            try:
                self.check_exits()
            except Exception as exc:
                log("ERROR in exit check:\n" + traceback.format_exc())
                self.notify.send(f"Error in exit checks: {type(exc).__name__}: {str(exc)[:200]}",
                                 key="exits", every_seconds=1800)
            self._stop.wait(self.cfg.check_seconds)

    # ---------- breakout strategy (mechanical, no AI) ----------
    def breakout_cycle(self, now_ms=None):
        """Trade the hourly candle that has just closed, once. Same steps as the backtest: the strongest signals
        go through the normal risk rules. Open positions are left to the exit watcher (stop, trail, target)."""
        cfg = self.cfg
        now_ms = int(time.time() * 1000) if now_ms is None else now_ms
        candle = now_ms // breakout.HOUR_MS * breakout.HOUR_MS
        if self.state.get("breakout_candle") == candle:
            return
        self.roll_daily()
        self.check_drawdown()
        late = (now_ms - candle) / 60_000
        if late > breakout.MAX_LATE_MINUTES:   # e.g. the bot was started or the PC woke up mid-hour
            with self.lock:
                self.state["breakout_candle"] = candle
                save_state(cfg.state_file, self.state)
            return
        self.live("scanning", reset=True)
        _, signals, checked = breakout.find_signals(self.data_ex, cfg, now_ms, log=log)
        if not checked:
            log("Breakout: no pair had its latest hourly candle yet; trying again")
            return
        with self.lock:
            self.state["breakout_candle"] = candle
            held = {p["symbol"] for p in self.positions}
            picks = [s for s in signals if s["symbol"] not in held][:breakout.MAX_CANDIDATES]
            log(f"Breakout: {checked} pairs checked, " + (", ".join(
                f"{s['symbol']} {s['side'].upper()} ({s['strength']:.2%} beyond)" for s in signals) or "no new breakout"))
            opened = 0
            for s in picks:
                if opened >= cfg.max_new_per_cycle:
                    break
                opened += self._take_breakout(s)
            save_state(cfg.state_file, self.state)

    def _take_breakout(self, s):
        cfg = self.cfg
        scfg = self.for_symbol(s["symbol"])
        price = self.executor.price(s["symbol"])
        market = {"change_24h_pct": s["change_24h_pct"],
                  "indicators": {cfg.timeframe: {"atr_pct": s["atr_pct"], "rsi14": s["rsi14"]}}}
        if cfg.market_filter:
            market["market_regime"] = self.market_regime()
        if cfg.max_correlated > 0:
            market["correlated_open"] = self.correlated_open(scfg, s["side"])
        decision = breakout.decision_for(s, price, cfg)
        equity = self.equity({s["symbol"]: price})
        approved, note = self.risk.check(decision, price, self.state, equity, symbol=s["symbol"], council=None,
                                         market=market)
        if approved["action"] in ("BUY", "SHORT"):
            try:
                self.open_position({**approved, "atr_pct": s["atr_pct"], "trail_atr": breakout.TRAIL_ATR}, price,
                                   decision, scfg, equity)
            except OrderRejected as exc:
                note += f" | order not placed: {exc}"
                approved = {"action": "HOLD"}
        log(f"  {s['symbol']}: {note}")
        self.state["recent_decisions"] = (self.state["recent_decisions"] + [{
            "time": now_iso(), "symbol": s["symbol"], "price": price, "judge_action": decision["action"],
            "executed": approved["action"], "note": note}])[-20:]
        append_jsonl(cfg.decisions_file, {"time": now_iso(), "type": "breakout", "price": price, "mode": cfg.mode,
                                          "symbol": s["symbol"], "equity": round(self.equity(), 4), "signal": s,
                                          "council": {"judge": decision}, "risk_note": note, "executed": approved})
        return approved["action"] in ("BUY", "SHORT")

    def run_breakout_forever(self):
        self._stop = threading.Event()
        threading.Thread(target=self._exit_watcher, name="exit-watcher", daemon=True).start()
        last_beat, last_tick, retry_at = 0.0, time.time(), 0.0
        log("Waiting for the next hourly candle to close. Most hours have no breakout; that is normal.")
        try:
            while True:
                now = time.time()
                if now - last_tick > 300:
                    log(f"WOKE UP after {(now - last_tick) / 60:.0f} min without running (PC asleep?). Stops were not "
                        "watched meanwhile, and breakouts in that time were missed.")
                last_tick = now
                if now % 3600 >= 5 and now >= retry_at:   # a few seconds for Binance to publish the closed candle
                    try:
                        self.breakout_cycle()
                        retry_at = now + 15
                    except Exception as exc:
                        retry_at = now + 60
                        log(f"NETWORK: breakout check failed ({type(exc).__name__}); retrying in a minute"
                            if is_network_error(exc) else "ERROR in breakout check:\n" + traceback.format_exc())
                        self.notify.send(f"Error in breakout check: {type(exc).__name__}", key="cycle", every_seconds=3600)
                if self.live_state.get("phase") != "idle" or now - last_beat >= 60:
                    nxt = datetime.fromtimestamp((now // 3600 + 1) * 3600, timezone.utc).isoformat(timespec="seconds")
                    self.live("idle" if self.live_state.get("phase") != "idle" else None, next_cycle=nxt, next_scan=nxt)
                    last_beat = now
                time.sleep(5)
        finally:
            self._stop.set()

    def run_forever(self):
        if self.cfg.strategy == "breakout":
            return self.run_breakout_forever()
        self._stop = threading.Event()
        watcher = threading.Thread(target=self._exit_watcher, name="exit-watcher", daemon=True)
        watcher.start()  # first check runs immediately, so a restart re-protects open positions at once
        next_cycle = 0.0
        last = self.state.get("last_cycle")
        if last:  # after a restart keep the schedule instead of re-running the council at once
            try:
                due = datetime.fromisoformat(last).timestamp() + self.cfg.loop_minutes * 60
                if due > time.time():
                    next_cycle = due
                    log(f"Last council cycle {last}; next one in {(due - time.time()) / 60:.0f} min. "
                        f"Exit checks are running now.")
            except ValueError:
                pass
        next_scan = time.time() + self.cfg.scan_minutes * 60
        last_beat = 0.0
        last_tick = time.time()
        try:
            while True:
                if self.cfg.scan_minutes > 0 and time.time() >= next_scan and time.time() < next_cycle - 60:
                    try:
                        self.run_cycle(review=False)  # look for new opportunities between full cycles
                    except Exception as exc:
                        if is_network_error(exc):
                            log(f"NETWORK: quick scan skipped ({type(exc).__name__})")
                        else:
                            log("ERROR in quick scan:\n" + traceback.format_exc())
                        self.notify.send(f"Error in quick scan: {type(exc).__name__}", key="scan", every_seconds=3600)
                    next_scan = time.time() + self.cfg.scan_minutes * 60
                if time.time() >= next_cycle:
                    next_scan = time.time() + self.cfg.scan_minutes * 60
                    self.network_failed = False
                    try:
                        self.run_cycle()
                    except Exception as exc:
                        if is_network_error(exc):
                            self.network_failed = True
                            log(f"NETWORK: council cycle skipped, Binance or the internet is unreachable "
                                f"({type(exc).__name__}); retrying in {NETWORK_RETRY_MINUTES} min")
                        else:
                            log("ERROR in council cycle:\n" + traceback.format_exc())
                            self.notify.send(f"Error in council cycle: {type(exc).__name__}: {str(exc)[:200]}",
                                             key="cycle", every_seconds=3600)
                    # after a network failure (e.g. just woke from sleep) try again soon instead of in hours
                    wait = NETWORK_RETRY_MINUTES if self.network_failed else self.cfg.loop_minutes
                    next_cycle = time.time() + wait * 60
                # idle status + countdowns; also a heartbeat every minute so the dashboard knows the bot is alive
                if self.live_state.get("phase") != "idle" or time.time() - last_beat >= 60:
                    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")
                    self.live("idle" if self.live_state.get("phase") != "idle" else None, next_cycle=iso(next_cycle),
                              next_scan=iso(next_scan) if self.cfg.scan_minutes > 0 else None)
                    last_beat = time.time()
                gap = time.time() - last_tick
                if gap > 300:
                    log(f"WOKE UP after {gap / 60:.0f} min without running (PC asleep?). Checking exits now; "
                        f"council in {NETWORK_RETRY_MINUTES} min.")
                    self.notify.send(f"The bot was paused for {gap / 60:.0f} min (PC asleep?). Stops were not watched meanwhile.")
                    self.check_exits()
                    next_cycle = min(next_cycle, time.time() + NETWORK_RETRY_MINUTES * 60)
                last_tick = time.time()
                if not watcher.is_alive():  # should never happen; restart it rather than run unprotected
                    log("exit watcher died - restarting it")
                    watcher = threading.Thread(target=self._exit_watcher, name="exit-watcher", daemon=True)
                    watcher.start()
                time.sleep(5)
        finally:
            self._stop.set()


def main():
    ap = argparse.ArgumentParser(description="Binance 5-agent AI trading bot")
    ap.add_argument("--mode", choices=["paper", "testnet", "live"])
    ap.add_argument("--market", choices=["spot", "futures"], help="override MARKET_TYPE")
    ap.add_argument("--once", action="store_true", help="run one council meeting and exit")
    ap.add_argument("--check-llm", action="store_true", help="test the AI provider key and models, then exit")
    ap.add_argument("--scan", action="store_true", help="rank all liquid pairs (no AI calls), then exit")
    ap.add_argument("--check-exchange", action="store_true",
                    help="testnet/live: read-only check of keys, balance, positions and open orders")
    ap.add_argument("--test-notify", action="store_true", help="send a Telegram test message")
    ap.add_argument("--telegram-chat-id", action="store_true", help="print chat ids that messaged your Telegram bot")
    ap.add_argument("--resume", action="store_true",
                    help="lift a drawdown-limit pause (MAX_DRAWDOWN_PCT) and reset the peak, then run as usual")
    ap.add_argument("--strategy", choices=["council", "breakout"],
                    help="breakout: the mechanical rule in breakout.py, paper only, with its own state file")
    args = ap.parse_args()

    cfg = Config().use_strategy(args.strategy)
    if args.mode:
        cfg.mode = args.mode
    if args.market:
        cfg.market_type = args.market
    if args.check_llm:
        raise SystemExit(0 if check_llm(cfg) else 1)
    if args.telegram_chat_id:
        if not cfg.telegram_bot_token:
            raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env first")
        chats = find_chat_ids(cfg.telegram_bot_token)
        if not chats:
            print("No messages yet: open your bot in Telegram, send it any message, then run this again.")
        for cid, name in chats:
            print(f"TELEGRAM_CHAT_ID={cid}    ({name})")
        return
    if args.test_notify:
        n = Notifier(cfg)
        if not n.enabled:
            raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env first")
        n.send("Test message from your trading bot. Notifications work.", wait=True)
        print("Sent (check Telegram).")
        return
    if args.check_exchange:
        if cfg.mode == "paper":
            raise SystemExit("--check-exchange needs --mode testnet (or live)")
        from executor import make_executor as _mk
        ex = _mk(cfg, {"paper_balance": 0}, None)
        summary = ex.account_summary() if hasattr(ex, "account_summary") else {
            "usdt_free": ex.quote_balance(), "positions": ex.exchange_positions()}
        print(json.dumps(summary, indent=2, default=str))
        return
    if args.scan:
        for i, r in enumerate(scan(make_data_exchange(cfg), cfg, log=log)[:20], 1):
            print(f"{i:>2}. {r['symbol']:<16} {r.get('direction', 'long'):<5} score {r['score']:+5.1f}  24h {r['change_24h_pct'] or 0:+6.1f}%  "
                  f"RSI {r['rsi']:>3.0f}  ATR {r['atr_pct']:.2f}%  | {', '.join(r['reasons'])}")
        return
    try:
        state_lock = lock_state(cfg.state_file)   # noqa: F841 - held until the process ends
    except AlreadyRunning as exc:
        raise SystemExit(f"The bot is already running ({exc}). Nothing was started.\n"
                         "Use the window where it runs, or stop that copy first with Ctrl+C.")
    bot = Bot(cfg)
    if args.resume:
        bot.resume()
    try:
        if args.once:
            bot.check_exits()
            bot.breakout_cycle() if cfg.strategy == "breakout" else bot.run_cycle()
        else:
            bot.run_forever()
    except KeyboardInterrupt:
        with bot.lock:
            save_state(cfg.state_file, bot.state)
        log("Stopped. State saved. (Open positions stay open; restart the bot to keep managing them.)")


if __name__ == "__main__":
    main()
