"""Backtest: replay historical Binance candles through the bot's own scanner and risk rules.

    python backtest.py                          # last 60 days, top 20 liquid pairs, settings from .env
    python backtest.py --days 120 --pairs 30
    python backtest.py --symbols BTC/USDT,ETH/USDT,SOL/USDT
    python backtest.py --market futures --rr 2.5 --stop-atr 2 --market-filter
    python backtest.py --days 180 --sweep        # try many settings, judged on data they were NOT tuned on

What it tests: the AI council is NOT replayed (5 AI calls per decision would cost far too much). Instead
every decision the council would be asked about is made mechanically:
  - candidates: the bot's own scanner (`scanner.score_pair`) on closed candles, top COUNCIL_CANDIDATES
    pairs scoring >= SCAN_MIN_SCORE, every LOOP_MINUTES (longs; shorts too in futures with ALLOW_SHORTS)
  - stop: --stop-atr x the 1h ATR from entry (default MIN_STOP_ATR, the closest stop the rules allow)
  - target: --rr x the stop distance, measured after fees (default MIN_REWARD_RISK + 0.5)
  - size: MAX_POSITION_PCT (spot) / RISK_PER_TRADE_PCT at LEVERAGE (futures, risk-based sizing)
  - every trade goes through the real `RiskManager.check` (stop limits, R:R after fees, no chasing,
    max positions, exposure, daily loss limit, trades per day, MARKET_FILTER, MAX_DRAWDOWN_PCT pause)
    plus the cooldown after a loss
  - exits: stop loss or take profit only (the Judge can close early or trail stops live; not modelled)

So the result answers: "do the scanner's picks, with the bot's risk rules and real fees, make money?"
It is not a prediction of what the AI agents would do, and past results do not predict future ones.

--sweep tries every combination of stop size, target, minimum scanner score and market filter. Picking the
best of many combinations on the same data finds luck, so it uses WALK-FORWARD testing: the period is cut
into segments; for each segment the best settings are chosen on the segments BEFORE it only, then scored on
that unseen segment. Only those out-of-sample results say anything about the future.

Known simplifications (all listed in the report): pairs are today's most liquid ones (survivorship bias),
fills at candle prices plus --slippage, stop checked before target when both are hit in one candle
(pessimistic), futures funding and order-size minimums ignored.

Downloads public candles from Binance (no API keys) and caches them in backtest_data/.
Results go to backtest_results/ (trades CSV, equity curve CSV, summary JSON; sweep CSV + JSON).
"""
import argparse
import dataclasses
import itertools
import json
import os
import re
import time
from datetime import datetime, timezone

import ccxt
import numpy as np
import pandas as pd

from config import Config
from market_data import add_indicators, make_data_exchange
from risk import RiskManager, return_correlation
from scanner import invert, liquid_pairs, market_regime, range_setup, score_pair

FAR_FUTURE = "9999-12-31T00:00:00+00:00"  # a cooldown the RiskManager always sees as active


def tf_ms(timeframe):
    return int(ccxt.Exchange.parse_timeframe(timeframe) * 1000)


def _safe(symbol):
    return re.sub(r"[^A-Za-z0-9]+", "_", symbol)


# ----------------------------------------------------------------------------- data
def fetch_history(ex, symbol, timeframe, since_ms, until_ms, cache_dir=None, refresh=False, log=print):
    """Closed OHLCV candles in [since, until), paginated, cached as CSV."""
    step = tf_ms(timeframe)
    since_ts, until_ts = pd.Timestamp(since_ms, unit="ms", tz="UTC"), pd.Timestamp(until_ms, unit="ms", tz="UTC")
    path = os.path.join(cache_dir, f"{_safe(symbol)}_{timeframe}.csv") if cache_dir else None
    if path and not refresh and os.path.exists(path):
        df = pd.read_csv(path, index_col="ts")
        df.index = pd.to_datetime(df.index, utc=True)
        if len(df) and df.index[0] <= since_ts + pd.Timedelta(milliseconds=step) and \
                df.index[-1] >= until_ts - pd.Timedelta(milliseconds=2 * step):
            return df[(df.index >= since_ts) & (df.index < until_ts)]
    rows, t = [], since_ms
    while t < until_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=t, limit=1000)
        if not batch:
            break
        rows += batch
        nxt = batch[-1][0] + step
        if nxt <= t:
            break
        t = nxt
    now_ms = int(time.time() * 1000)
    rows = [r for r in rows if r[0] + step <= now_ms]  # drop the candle that is still forming
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).drop_duplicates("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("ts").sort_index()
    if path and len(df):
        os.makedirs(cache_dir, exist_ok=True)
        df.to_csv(path)
    return df[(df.index >= since_ts) & (df.index < until_ts)]


def download(cfg, symbols, start_ms, end_ms, cache_dir="backtest_data", refresh=False, log=print):
    """{symbol: (lower-TF candles, higher-TF candles)} with enough history before `start` for the EMA200."""
    ex = make_data_exchange(cfg)
    # 35 days at least: the entry rules look back up to 30 days
    warm_l, warm_h = max(260 * tf_ms(cfg.timeframe), 35 * 86_400_000), 260 * tf_ms(cfg.higher_timeframe)
    data = {}
    for i, sym in enumerate(symbols, 1):
        try:
            ltf = fetch_history(ex, sym, cfg.timeframe, start_ms - warm_l, end_ms, cache_dir, refresh)
            htf = fetch_history(ex, sym, cfg.higher_timeframe, start_ms - warm_h, end_ms, cache_dir, refresh)
        except ccxt.BaseError as exc:
            log(f"  {sym}: download failed ({type(exc).__name__}), skipped")
            continue
        log(f"  [{i}/{len(symbols)}] {sym}: {len(ltf)} x {cfg.timeframe}, {len(htf)} x {cfg.higher_timeframe}")
        if len(ltf) > 260 and len(htf) > 60:
            data[sym] = (ltf, htf)
        else:
            log(f"  {sym}: not enough history, skipped")
    return data


# ----------------------------------------------------------------------------- simulation helpers
def exit_fill(side, o, h, l, stop, target, slippage=0.0):
    """Where a stop/target position exits inside one candle, or (None, None).
    Gaps through the stop fill at the open; when the stop and target are both inside the candle the stop
    is assumed to come first (pessimistic). A resting take-profit limit order fills at its price."""
    if side == "long":
        if o <= stop:
            return o * (1 - slippage), "stop loss hit"
        if l <= stop:
            return stop * (1 - slippage), "stop loss hit"
        if h >= target:
            return target, "take profit hit"
    else:
        if o >= stop:
            return o * (1 + slippage), "stop loss hit"
        if h >= stop:
            return stop * (1 + slippage), "stop loss hit"
        if l <= target:
            return target, "take profit hit"
    return None, None


class _Series:
    """One pair, with indicators precomputed on the whole history (and on the mirrored series for shorts)."""

    def __init__(self, ltf_raw, htf_raw, l_ms, h_ms, shorts):
        self.ltf = add_indicators(ltf_raw)
        self.htf = add_indicators(htf_raw)
        self.ltf_inv = add_indicators(invert(ltf_raw)) if shorts else None
        self.htf_inv = add_indicators(invert(htf_raw)) if shorts else None
        self.pos = {ts: i for i, ts in enumerate(self.ltf.index)}
        l_close = self.ltf.index.as_unit("ms").asi8 + l_ms   # epoch ms, whatever unit pandas stored
        h_close = self.htf.index.as_unit("ms").asi8 + h_ms
        # number of higher-TF candles already CLOSED when each lower-TF candle closes
        self.h_count = np.searchsorted(h_close, l_close, side="right")
        self.per_day = max(int(86_400_000 // l_ms), 1)
        self.o, self.h = self.ltf["open"].to_numpy(), self.ltf["high"].to_numpy()
        self.l, self.c = self.ltf["low"].to_numpy(), self.ltf["close"].to_numpy()
        self.atr, self.rsi = self.ltf["atr"].to_numpy(), self.ltf["rsi"].to_numpy()
        self.ema200 = self.ltf["ema200"].to_numpy()
        self.bb_mid = self.ltf["bb_mid"].to_numpy()


@dataclasses.dataclass
class Options:
    days: int = 60
    rr: float = None          # target as a multiple of the stop, after fees (default MIN_REWARD_RISK + 0.5)
    stop_atr: float = None    # stop distance in 1h ATRs (default MIN_STOP_ATR)
    slippage: float = 0.0005  # on market fills (entries, stops, time stops)
    start_balance: float = None
    # trade management (None = the .env setting, 0 = off)
    breakeven_r: float = None     # stop to entry + fees once the trade is +N R
    trail_atr: float = None       # trail the stop N x entry ATR behind the best price (target kept)
    max_hold_hours: float = None  # time stop
    partial_r: float = 0.0        # close partial_frac of the position at +N R, then stop to breakeven
    partial_frac: float = 0.5
    # fees: maker_fee for limit fills (take profits, and entries with maker_entry); bnb_discount cuts all fees
    maker_fee: float = None
    maker_entry: bool = False
    bnb_discount: float = 0.0
    # ideas tested in the backtest only
    range_mode: bool = False      # also trade mean-reversion setups in sideways markets (scanner.range_setup)
    avg_adds: int = 0             # AVERAGING DOWN: add up to N times as price moves against the position...
    avg_step_atr: float = 1.0     # ...every N x ATR, each add avg_mult x the previous size, exit at break-even;
    avg_mult: float = 1.0         # no stop until the last add (then stop_atr below it). Not available live.


@dataclasses.dataclass
class Prepared:
    """Everything that does not depend on the settings being tested: series, time grid, scanner scores."""
    cfg: Config
    series: dict
    grid: list           # lower-TF candle open times inside the test period
    signals: dict        # scan time -> {"ranked": [(score, symbol, side, i, chg)], "range": [...], "regime": ...}
    l_ms: int


def prepare(cfg, data, start=None, log=print):
    """Precompute indicators and the scanner's ranking at every scan time (the slow part, done once)."""
    shorts = cfg.is_futures and cfg.allow_shorts
    l_ms, h_ms = tf_ms(cfg.timeframe), tf_ms(cfg.higher_timeframe)
    step = max(int(round(cfg.loop_minutes * 60_000 / l_ms)), 1)
    max_stop = cfg.effective_max_stop_pct
    series = {s: _Series(l, h, l_ms, h_ms, shorts) for s, (l, h) in data.items()}
    grid = sorted(set().union(*(set(sr.ltf.index) for sr in series.values()))) if series else []
    if start is not None:
        grid = [t for t in grid if t >= start]
    if not grid:
        raise SystemExit("no candles in the backtest period")
    bench = series.get(cfg.symbol_for(cfg.market_filter_symbol))
    signals = {}
    for gi, t in enumerate(grid):
        if gi % step:
            continue
        ranked, ranged = [], []
        for s, sr in series.items():
            i = sr.pos.get(t)
            if i is None or i < 210:
                continue
            k = sr.h_count[i]
            if k < 60 or np.isnan(sr.ema200[i]):
                continue
            chg = (sr.c[i] / sr.c[i - sr.per_day] - 1) * 100 if i >= sr.per_day else None
            lo, ho = max(i - 249, 0), max(k - 250, 0)
            ltf, htf = sr.ltf.iloc[lo:i + 1], sr.htf.iloc[ho:k]
            sc, _, _ = score_pair(ltf, htf, chg, max_stop, chase_pct=cfg.chase_max_24h_pct, min_stop_atr=cfg.min_stop_atr)
            side = "long"
            r_sc, r_tp = range_setup(ltf, htf)
            r_side = "long"
            if shorts:
                ltf_i, htf_i = sr.ltf_inv.iloc[lo:i + 1], sr.htf_inv.iloc[ho:k]
                s_sc, _, _ = score_pair(ltf_i, htf_i, -chg if chg is not None else None, max_stop,
                                        chase_pct=cfg.chase_max_24h_pct, min_stop_atr=cfg.min_stop_atr)
                if s_sc > sc:
                    side, sc = "short", s_sc
                rs_sc, _ = range_setup(ltf_i, htf_i)
                if rs_sc > r_sc:
                    r_sc, r_tp, r_side = rs_sc, float(sr.bb_mid[i]), "short"
            ranked.append((sc, s, side, i, chg))
            if r_sc > 0:
                ranged.append((r_sc, s, r_side, i, chg, r_tp))
        ranked.sort(key=lambda r: r[0], reverse=True)
        ranged.sort(key=lambda r: r[0], reverse=True)
        regime = None
        if bench is not None:
            j = bench.pos.get(t)
            if j is not None:
                regime = market_regime(bench.htf.iloc[:bench.h_count[j]])
        signals[t] = {"ranked": ranked, "range": ranged, "regime": regime}
    return Prepared(cfg, series, grid, signals, l_ms)


def simulate(cfg, prep, opts, window=None):
    """Replay one settings combination over prep.grid (or the sub-range window=(from, to) of open times).
    Returns (summary, trades, equity curve)."""
    rr = opts.rr if opts.rr is not None else cfg.min_reward_risk + 0.5
    stop_atr = opts.stop_atr if opts.stop_atr is not None else cfg.min_stop_atr
    be_r = opts.breakeven_r if opts.breakeven_r is not None else cfg.breakeven_r
    trail = opts.trail_atr if opts.trail_atr is not None else cfg.trail_atr
    max_hold = opts.max_hold_hours if opts.max_hold_hours is not None else cfg.max_hold_hours
    disc = 1 - max(min(opts.bnb_discount, 1.0), 0.0)
    taker = cfg.trade_fee_rate * disc
    maker = (opts.maker_fee if opts.maker_fee is not None else cfg.trade_fee_rate) * disc
    fee_entry = maker if opts.maker_entry else taker
    slip_entry = 0.0 if opts.maker_entry else opts.slippage
    futures = cfg.is_futures
    mmr = cfg.maintenance_margin_rate
    series, l_ms = prep.series, prep.l_ms
    grid = prep.grid if window is None else [t for t in prep.grid if window[0] <= t < window[1]]
    if not grid:
        raise ValueError("empty backtest window")
    risk = RiskManager(cfg)

    cash = opts.start_balance if opts.start_balance is not None else cfg.paper_start_balance
    start_equity = peak = cash
    positions, trades, curve, rejects = [], [], [], {}
    cooldowns = {}   # symbol -> sim time the cooldown ends
    halted = None
    loss_streak = 0
    daily = {"date": None, "realized_pnl": 0.0, "trades": 0, "start_equity": cash}
    last_close = {}
    scans = candidates = adds_done = 0

    def dsign(p):
        return 1 if p["side"] == "long" else -1

    def value(p, px):
        if futures:
            return max(p["margin"] + dsign(p) * (px - p["entry_price"]) * p["qty"], 0.0)
        return p["qty"] * px

    def equity():
        return cash + sum(value(p, last_close.get(p["symbol"], p["entry_price"])) for p in positions)

    def close(p, px, reason, when, fee_rate):
        nonlocal cash, loss_streak
        if futures:
            gross = dsign(p) * (px - p["entry_price"]) * p["qty"]
            fee_out = p["qty"] * px * fee_rate
            proceeds = max(p["margin"] + gross - fee_out, 0.0)
        else:
            fee_out = p["qty"] * px * fee_rate
            proceeds = p["qty"] * px - fee_out
        cash += proceeds
        pnl = p["realized"] + proceeds - p["cost"]
        daily["realized_pnl"] += pnl
        positions.remove(p)
        loss_streak = loss_streak + 1 if pnl < 0 else 0
        if pnl < 0 and cfg.cooldown_hours > 0:
            cooldowns[p["symbol"]] = when + pd.Timedelta(hours=cfg.cooldown_hours)
        trades.append({"symbol": p["symbol"], "side": p["side"], "kind": p["kind"], "opened_at": str(p["opened_at"]),
                       "closed_at": str(when), "entry": p["entry_price"], "exit": px,
                       "stop_loss": p["stop_loss"], "take_profit": p["take_profit"], "leverage": p.get("leverage"),
                       "score": p["score"], "adds": p["adds"], "partial": p["partial_done"],
                       "cost": round(p["cost"], 6), "pnl": round(pnl, 6), "r": round(pnl / p["risk_cash"], 4),
                       "pnl_pct": round(pnl / p["cost"] * 100, 4) if p["cost"] else 0.0,
                       "fees": round(p["fees"] + fee_out, 6), "exit_reason": reason,
                       "hours": round((when - p["opened_at"]).total_seconds() / 3600, 2)})

    def partial_close(p, px):
        nonlocal cash
        q = p["qty"] * opts.partial_frac
        fee = q * px * maker
        if futures:
            m = p["margin"] * opts.partial_frac
            proceeds = max(m + dsign(p) * (px - p["entry_price"]) * q - fee, 0.0)
            p["margin"] -= m
        else:
            proceeds = q * px - fee
        p["qty"] -= q
        p["realized"] += proceeds
        p["fees"] += fee
        p["partial_done"] = True
        cash += proceeds

    def add_to(p, px):
        """Averaging down: buy more at px (market), lower the average entry, retarget break-even."""
        nonlocal cash, adds_done
        d = dsign(p)
        alloc = min(p["base_alloc"] * opts.avg_mult ** (p["adds"] + 1), cash * 0.995)
        if alloc <= 0:
            p["adds_left"] = 0
            return
        if futures:
            lev = p["leverage"]
            fee = alloc * lev * taker
            if alloc + fee > cash:
                alloc = cash / (1 + lev * taker)
                fee = alloc * lev * taker
            q = alloc * lev / px
            p["margin"] += alloc
            p["cost"] += alloc + fee
            cash -= alloc + fee
        else:
            fee = alloc * taker
            q = alloc * (1 - taker) / px
            p["cost"] += alloc
            cash -= alloc
        p["entry_price"] = (p["entry_price"] * p["qty"] + px * q) / (p["qty"] + q)
        p["qty"] += q
        p["fees"] += fee
        p["adds"] += 1
        p["adds_left"] -= 1
        adds_done += 1
        p["take_profit"] = p["entry_price"] * (1 + d * (2 * taker + 0.001))   # "back to break-even, then out"
        p["next_add"] = px - d * opts.avg_step_atr * p["atr_abs"]
        if p["adds_left"] <= 0:
            p["stop_loss"] = px - d * stop_atr * p["atr_abs"]

    def correlated_open(sym, side, i):
        if cfg.max_correlated <= 0:
            return None
        a = series[sym].c[max(i - 719, 0):i + 1]
        n = 0
        for p in positions:
            if p["side"] != side:
                continue
            o = series[p["symbol"]]
            j = o.pos.get(grid_t)
            if j is None:
                continue
            c = return_correlation(a, o.c[max(j - 719, 0):j + 1])
            if c is not None and c > cfg.correlation_threshold:
                n += 1
        return n

    for grid_t in grid:
        t = grid_t
        closed_at = t + pd.Timedelta(milliseconds=l_ms)
        day = closed_at.date().isoformat()
        if daily["date"] != day:
            daily = {"date": day, "realized_pnl": 0.0, "trades": 0, "start_equity": equity()}

        # 1. manage open positions on this candle (opened at an earlier candle's close)
        for p in list(positions):
            sr = series[p["symbol"]]
            i = sr.pos.get(t)
            if i is None or t <= p["opened_candle"]:
                continue
            d = dsign(p)
            o, h, l, c = sr.o[i], sr.h[i], sr.l[i], sr.c[i]
            adverse, favour = (l, h) if d == 1 else (h, l)
            added = False
            while p["adds_left"] > 0 and (adverse - p["next_add"]) * d <= 0:   # a crash candle can fill several
                added = True
                add_to(p, (o if (o - p["next_add"]) * d <= 0 else p["next_add"]) * (1 + d * opts.slippage))
            if futures:
                liq = p["entry_price"] - d * (p["margin"] - mmr * p["qty"] * p["entry_price"]) / p["qty"]
                # the stop sits before the liquidation price and fills first, unless the candle opened beyond it
                # or there is no stop yet (averaging down)
                if (o - liq) * d <= 0 or ((adverse - liq) * d <= 0 and (p["stop_loss"] - liq) * d <= 0):
                    close(p, liq, "liquidated", closed_at, taker)
                    continue
            # after an add, this candle's favourable extreme may have come BEFORE the add: no profit-taking on it
            target = p["take_profit"] if not added else (float("inf") if d == 1 else 0.0)
            px, why = exit_fill(p["side"], o, h, l, p["stop_loss"], target, opts.slippage)
            if px is not None:
                close(p, px, why, closed_at, maker if why.startswith("take") else taker)
                continue
            be_price = p["entry_price"] * (1 + d * 2 * taker)

            def tighten(new_stop):
                if (new_stop - p["stop_loss"]) * d > 0 and (c - new_stop) * d > 0:
                    p["stop_loss"] = new_stop
            if opts.partial_r > 0 and not p["partial_done"] and p["adds"] == 0:
                lvl = p["entry_price"] + d * opts.partial_r * p["risk_abs"]
                if (favour - lvl) * d >= 0:
                    partial_close(p, lvl)
                    tighten(be_price)
            if be_r > 0 and p["adds"] == 0 and (favour - (p["entry_price"] + d * be_r * p["risk_abs"])) * d >= 0:
                tighten(be_price)
            if trail > 0 and p["adds"] == 0:
                p["best"] = max(p["best"], favour) if d == 1 else min(p["best"], favour)
                tighten(p["best"] - d * trail * p["atr_abs"])
            if max_hold > 0 and (closed_at - p["opened_at"]).total_seconds() >= max_hold * 3600:
                close(p, c * (1 - d * opts.slippage), "time stop", closed_at, taker)
        for s, sr in series.items():
            i = sr.pos.get(t)
            if i is not None:
                last_close[s] = sr.c[i]

        # 2. drawdown circuit breaker (same rule as Bot.check_drawdown; no --resume inside a backtest)
        eq = equity()
        peak = max(peak, eq)
        if cfg.max_drawdown_pct > 0 and not halted and eq <= peak * (1 - cfg.max_drawdown_pct):
            halted = {"time": str(closed_at), "drawdown_pct": round((1 - eq / peak) * 100, 2)}

        # 3. scan time: the best candidates go through the real risk rules
        sig = prep.signals.get(t)
        if sig is not None:
            scans += 1
            held = {p["symbol"] for p in positions}
            picks = [(r[0], r[1], r[2], r[3], r[4], None, "trend") for r in sig["ranked"]
                     if r[0] >= cfg.scan_min_score and r[1] not in held]
            if opts.range_mode:
                picks += [(r[0], r[1], r[2], r[3], r[4], r[5], "range") for r in sig.get("range", [])
                          if r[1] not in held]
                picks.sort(key=lambda r: r[0], reverse=True)
                seen, uniq = set(), []
                for r in picks:
                    if r[1] not in seen:
                        seen.add(r[1])
                        uniq.append(r)
                picks = uniq
            opened = 0
            for sc, s, side, i, chg, r_target, kind in picks[:cfg.council_candidates]:
                if opened >= cfg.max_new_per_cycle:
                    break
                candidates += 1
                sr = series[s]
                d = 1 if side == "long" else -1
                price = sr.c[i] * (1 + d * slip_entry)
                atr_abs = sr.atr[i]
                atr_pct = atr_abs / sr.c[i] * 100
                stop_dist = stop_atr * atr_pct / 100
                tp = r_target if r_target is not None else price * (1 + d * (rr * (stop_dist + 2 * fee_entry) + 2 * fee_entry))
                decision = {"action": "BUY" if side == "long" else "SHORT", "confidence": 1.0,
                            "position_size_pct": cfg.max_position_pct, "risk_pct": cfg.risk_per_trade_pct,
                            "leverage": cfg.leverage, "stop_loss": price * (1 - d * stop_dist), "take_profit": tp}
                market = {"change_24h_pct": chg, "market_regime": sig["regime"],
                          "correlated_open": correlated_open(s, side, i),
                          "indicators": {cfg.timeframe: {"atr_pct": atr_pct, "rsi14": sr.rsi[i]}}}
                active = {x: FAR_FUTURE for x, until in cooldowns.items() if until > closed_at}
                state = {"positions": positions, "daily": daily, "cooldowns": active, "loss_streak": loss_streak,
                         **({"halted": halted} if halted else {})}
                eq = equity()
                approved, note = risk.check(decision, price, state, eq, symbol=s, council=None, market=market)
                if approved["action"] not in ("BUY", "SHORT"):
                    key = re.sub(r"\b[A-Z0-9]+/[A-Z]+(:[A-Z]+)?\b", "<pair>", note.split(" (")[0])
                    key = re.sub(r"[-+]?\d[\d.,:%x]*", "#", key)[:90]
                    rejects[key] = rejects.get(key, 0) + 1
                    continue
                alloc = min(eq * approved["size_pct"], cash * 0.995)
                if alloc <= 0:
                    continue
                if futures:
                    lev = int(approved.get("leverage") or cfg.leverage)
                    margin = alloc
                    fee_in = margin * lev * fee_entry
                    if margin + fee_in > cash:
                        margin = cash / (1 + lev * fee_entry)
                        fee_in = margin * lev * fee_entry
                    qty = margin * lev / price
                    cost = margin + fee_in
                    cash -= cost
                else:
                    lev, margin, fee_in = None, 0.0, alloc * fee_entry
                    qty = alloc * (1 - fee_entry) / price
                    cost = alloc
                    cash -= alloc
                stop = approved["stop_loss"]
                p = {"symbol": s, "side": side, "kind": kind, "entry_price": price, "qty": qty, "cost": cost,
                     "margin": margin, "leverage": lev, "stop_loss": stop, "take_profit": approved["take_profit"],
                     "opened_at": closed_at, "opened_candle": t, "fees": fee_in, "score": sc, "realized": 0.0,
                     "risk_abs": abs(price - stop), "risk_cash": max(abs(price - stop) * qty, 1e-12), "atr_abs": atr_abs, "best": price, "partial_done": False,
                     "adds": 0, "adds_left": 0, "base_alloc": alloc}
                if opts.avg_adds > 0:
                    # the user's method: no stop while averaging; adds every avg_step_atr against the position
                    p.update(adds_left=opts.avg_adds, stop_loss=0.0 if d == 1 else float("inf"),
                             next_add=price - d * opts.avg_step_atr * atr_abs)
                positions.append(p)
                daily["trades"] += 1
                opened += 1

        curve.append({"time": str(closed_at), "equity": round(equity(), 6), "open_positions": len(positions)})

    end_time = grid[-1] + pd.Timedelta(milliseconds=l_ms)
    for p in list(positions):  # still open at the end: valued at the last close
        close(p, last_close.get(p["symbol"], p["entry_price"]), "end of test (still open)", end_time, taker)
    summary = summarize(trades, curve, start_equity, cash, rejects, cfg,
                        {"rr": rr, "stop_atr": stop_atr, "slippage": opts.slippage, "scans": scans,
                         "candidates_considered": candidates, "pairs": len(series),
                         "market_filter": cfg.market_filter, "max_drawdown_limit_pct": cfg.max_drawdown_pct,
                         "breakeven_r": be_r, "trail_atr": trail, "max_hold_hours": max_hold,
                         "partial": [opts.partial_r, opts.partial_frac] if opts.partial_r else None,
                         "fees": {"taker": taker, "maker": maker, "entry": fee_entry},
                         "range_mode": opts.range_mode,
                         "averaging_down": ({"adds": opts.avg_adds, "step_atr": opts.avg_step_atr,
                                             "mult": opts.avg_mult, "adds_done": adds_done} if opts.avg_adds else None),
                         "from": str(grid[0]), "to": str(end_time)})
    summary["drawdown_pause"] = halted
    return summary, trades, curve


def run_backtest(cfg, data, opts, start=None, log=print):
    """Simulate on {symbol: (ltf, htf)}. Returns (summary dict, trades list, equity curve list)."""
    return simulate(cfg, prepare(cfg, data, start, log), opts)


# ----------------------------------------------------------------------------- entry rules
ENTRY_RULES = {
    "scanner": "the bot's own scanner (what it trades today)",
    "breakout": "first close above the 20-day high (short: below the 20-day low)",
    "strength": "one of the 3 strongest pairs over 30 days, and up (short: the 3 weakest, and down)",
    "dip": "RSI(2) below 10 above the EMA200 (short: above 90 below the EMA200)",
}
# Textbook parameters, fixed before looking at any result. Do not tune them on the period you then report.
EXITS = {"target 2R": dict(rr=2.0, trail_atr=0.0), "trail 3 ATR": dict(rr=10.0, trail_atr=3.0)}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(100)


def _rule_strength(sr, rule, side):
    """Signal strength per candle (NaN = no signal) of one entry rule; shorts are the mirror image."""
    c, up = sr.ltf["close"], side == "long"
    if rule == "breakout":
        n = 20 * sr.per_day
        level = (sr.ltf["high"].rolling(n).max() if up else sr.ltf["low"].rolling(n).min()).shift(1)
        beyond = (c > level) if up else (c < level)
        return (c / level - 1).abs().where(beyond & ~beyond.shift(1, fill_value=False)).to_numpy()
    if rule == "strength":
        ret = c / c.shift(30 * sr.per_day) - 1
        return (ret.where(ret > 0) if up else (-ret).where(ret < 0)).to_numpy()
    if rule == "dip":
        r2, ema = _rsi(c, 2), sr.ltf["ema200"]
        return ((10 - r2).where((r2 < 10) & (c > ema)) if up else (r2 - 90).where((r2 > 90) & (c < ema))).to_numpy()
    raise ValueError(f"unknown entry rule: {rule}")


def entry_signals(prep, rule, seed=0, prob=1.0, short_share=0.0):
    """The same Prepared with another entry rule in place of the scanner (shorts too in futures with
    ALLOW_SHORTS). Every value used at candle i comes from candles up to and including i, which is closed when
    the trade opens at its close. rule="random": each pair is a candidate with probability `prob`, short with
    probability `short_share`: the benchmark a real edge must beat."""
    if rule == "scanner":
        return prep
    rng = np.random.default_rng(seed)
    sides = ("long", "short") if prep.cfg.is_futures and prep.cfg.allow_shorts else ("long",)
    strength = {} if rule == "random" else {(s, side): _rule_strength(sr, rule, side)
                                            for s, sr in prep.series.items() for side in sides}
    signals = {}
    for t, sig in prep.signals.items():
        by_side = {side: [] for side in ("long", "short")}
        for _, s, _, i, chg in sorted(sig["ranked"], key=lambda r: r[1]):
            if rule == "random":
                if rng.random() < prob:
                    side = "short" if rng.random() < short_share else "long"
                    by_side[side].append((rng.random(), s, side, i, chg))
                continue
            for side in sides:
                if not np.isnan(strength[s, side][i]):
                    by_side[side].append((strength[s, side][i], s, side, i, chg))
        rows = []
        for group in by_side.values():
            group.sort(key=lambda r: r[0], reverse=True)
            rows += group[:3] if rule == "strength" else group
        rows.sort(key=lambda r: r[0], reverse=True)
        # 1000: these rules are yes/no, so SCAN_MIN_SCORE (a scanner scale) must not filter them
        signals[t] = {"ranked": [(1000 + r[0], *r[1:]) for r in rows], "range": [], "regime": sig["regime"]}
    return dataclasses.replace(prep, signals=signals)


def _random_like(cfg, prep, opts, trades, runs):
    """Average R per trade of `runs` random-entry replays with about as many trades as the rule took and the
    same share of shorts (so a falling market does not flatter a rule that simply shorts more)."""
    count, share = len(trades), float(np.mean([t["side"] == "short" for t in trades]))
    prob = 0.01
    for k in range(8):   # find the probability that gives a similar number of trades
        n = simulate(cfg, entry_signals(prep, "random", 10_000 + k, prob, share), opts)[0]["trades"]
        if abs(n - count) <= max(0.07 * count, 2) or (prob >= 1 and n < count):
            break
        prob = min(max(prob * count / max(n, 1), 1e-5), 1.0)
    out = []
    for seed in range(runs):
        tr = simulate(cfg, entry_signals(prep, "random", seed, prob, share), opts)[1]
        if tr:
            out.append(float(np.mean([t["r"] for t in tr])))
    return np.array(out)


def run_entries(cfg, prep, runs=200):
    """Every entry rule x exit against random entries with the same exit and a similar number of trades."""
    cfg = dataclasses.replace(cfg, max_drawdown_pct=0, council_candidates=max(cfg.council_candidates, 3))
    rows = []
    for exit_name, kw in EXITS.items():
        opts = Options(**kw)
        for rule in ENTRY_RULES:
            s, trades, _ = simulate(cfg, entry_signals(prep, rule), opts)
            avg = float(np.mean([t["r"] for t in trades])) if trades else None
            rnd = _random_like(cfg, prep, opts, trades, runs) if trades and runs else np.array([])
            rows.append({"entry": rule, "exit": exit_name, "return_pct": s["total_return_pct"],
                         "max_drawdown_pct": s["max_drawdown_pct"], "trades": s["trades"],
                         "win_rate_pct": s["win_rate_pct"], "profit_factor": s["profit_factor"],
                         "by_side": s["by_side"], "exits": s["by_exit_reason"],
                         "avg_R": round(avg, 4) if trades else None,
                         "random_avg_R": round(float(rnd.mean()), 4) if len(rnd) else None,
                         "beats_random_pct": round(float((avg > rnd).mean() * 100), 1) if len(rnd) else None,
                         "refused": s["rejected_by_risk_rules"]})
    return rows


def print_entries(rows):
    print("\n" + "=" * 100)
    print(" ENTRY RULES (same risk rules and fees) vs RANDOM entries that trade about as often")
    print("=" * 100)
    print(f" {'entry':<10}{'exit':<13}{'return':>9}{'max dd':>9}{'trades':>8}{'win%':>7}{'PF':>7}"
          f"{'avg R':>11}{'random':>9}{'beats random':>14}")
    for r in rows:
        f = lambda v, spec, suf="": format(v, spec) + suf if v is not None else "-"
        print(f" {r['entry']:<10}{r['exit']:<13}{r['return_pct']:>+8.2f}%{r['max_drawdown_pct']:>8.1f}%{r['trades']:>8}"
              f"{f(r['win_rate_pct'], '.1f'):>7}{f(r['profit_factor'], '.2f'):>7}{f(r['avg_R'], '+.3f'):>11}"
              f"{f(r['random_avg_R'], '+.3f'):>9}{f(r['beats_random_pct'], '.0f', '%'):>14}")
    print("-" * 100)
    print(" avg R = average result per trade, in multiples of the amount risked to the stop (after fees).")
    print(" beats random = share of random-entry runs with a worse average trade. 50% is a coin flip; with this many")
    print(" rules tried, one above 90% somewhere is expected by luck. Trust only what repeats in other periods (--until).")
    print("=" * 100)


# ----------------------------------------------------------------------------- idea comparison
def compare_variants(cfg):
    """Each idea alone against the baseline (same data). Returns [(name, cfg, Options, note)]."""
    R = dataclasses.replace
    base = Options()
    return [
        ("baseline (current settings)", cfg, base, ""),
        ("1 breakeven stop at +1R", cfg, R(base, breakeven_r=1.0), ""),
        ("2 half off at +1R, rest to target", cfg, R(base, partial_r=1.0, partial_frac=0.5), ""),
        ("3 trailing stop 2 ATR, target 6R", cfg, R(base, trail_atr=2.0, rr=6.0), ""),
        ("5 time stop 24 h", cfg, R(base, max_hold_hours=24), ""),
        ("6 losing streak: half size after 3", R(cfg, loss_streak_n=3, loss_streak_size_mult=0.5), base, ""),
        ("7 correlation: max 1 per direction", R(cfg, max_correlated=1, correlation_threshold=0.7), base, ""),
        ("8 maker entries + BNB fee discount", cfg, R(base, maker_entry=True, bnb_discount=0.25 if not cfg.is_futures else 0.10),
         "optimistic: assumes every limit entry fills"),
        ("9 range mode added", cfg, R(base, range_mode=True), ""),
        ("10 averaging down: 3 adds, 1 ATR, exit break-even", cfg, R(base, avg_adds=3, avg_step_atr=1.0), "no stop until the 3rd add"),
        ("best from sweep: score>=4 + market filter", R(cfg, scan_min_score=4.0, market_filter=True), base, ""),
    ]


def run_compare(cfg, prep):
    """Each variant on the whole period and on each half separately (does it hold up in both?).
    Variants that change the timeframe need different candles, so they are run with --timeframe instead."""
    # the drawdown pause would stop the losing variants early and make their totals look alike
    cfg = dataclasses.replace(cfg, max_drawdown_pct=0)
    mid = prep.grid[len(prep.grid) // 2]
    halves = ((prep.grid[0], mid), (mid, prep.grid[-1] + pd.Timedelta(days=1)))
    rows = []
    for name, vcfg, vopts, note in compare_variants(cfg):
        s, trades, _ = simulate(vcfg, prep, vopts)
        worst = min((t["pnl"] for t in trades), default=0.0)
        s["worst_trade"] = round(worst, 4)
        h = [simulate(vcfg, prep, vopts, window=w)[0]["total_return_pct"] for w in halves]
        rows.append((name, s, h, note))
    return rows


def print_compare(rows):
    print("\n" + "=" * 110)
    print(" IDEA COMPARISON (each idea alone vs the baseline, same period and pairs)")
    print("=" * 110)
    print(f" {'idea':<46} {'return':>8} {'1st half':>8} {'2nd half':>8} {'max dd':>7} {'trades':>6} {'win%':>6} "
          f"{'PF':>6} {'fees':>7} {'worst':>8}")
    for name, s, h, note in rows:
        wr = s["win_rate_pct"] if s["win_rate_pct"] is not None else "-"
        print(f" {name[:46]:<46} {s['total_return_pct']:>+7.2f}% {h[0]:>+7.2f}% {h[1]:>+7.2f}% "
              f"{s['max_drawdown_pct']:>6.1f}% {s['trades']:>6} {wr:>6} {s['profit_factor'] or '-':>6} "
              f"{s['fees_paid']:>7.2f} {s['worst_trade']:>+8.2f}" + (f"  ({note})" if note else ""))
    print("-" * 110)
    print(" worst = the single worst trade in USDT. An idea worth trusting should help in BOTH halves, not just overall.")
    print(" MAX_DRAWDOWN_PCT is off here, so that every variant trades the whole period.")
    print(" One period, not a forecast; the AI agents are not replayed. Idea 4 (4h charts): run with --timeframe 4h.")
    print("=" * 110)


# ----------------------------------------------------------------------------- walk-forward sweep
SWEEP_GRID = {"stop_atr": (1.5, 2.0, 2.5, 3.0), "rr": (1.5, 2.0, 3.0), "scan_min_score": (2.0, 3.0, 4.0),
              "market_filter": (False, True)}


def _combos(grid):
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def _run_combo(base_cfg, prep, opts, combo, window=None):
    cfg = dataclasses.replace(base_cfg, scan_min_score=combo["scan_min_score"], market_filter=combo["market_filter"])
    o = dataclasses.replace(opts, stop_atr=combo["stop_atr"], rr=combo["rr"])
    return simulate(cfg, prep, o, window)[0]


def _row(combo, s):
    return {**combo, "return_pct": s["total_return_pct"], "max_drawdown_pct": s["max_drawdown_pct"],
            "trades": s["trades"], "win_rate_pct": s["win_rate_pct"], "profit_factor": s["profit_factor"]}


def walk_forward(cfg, prep, opts, segments=4, grid=None, min_trades=10, log=print):
    """Anchored walk-forward: for segment k (k >= 1) pick the combo with the best return on segments 0..k-1
    (at least `min_trades` trades), then score it on segment k, which it has never seen."""
    grid = grid or SWEEP_GRID
    combos = _combos(grid)
    times = prep.grid
    cuts = [times[int(len(times) * j / segments)] for j in range(segments)] + [times[-1] + pd.Timedelta(seconds=1)]
    current = {"stop_atr": opts.stop_atr if opts.stop_atr is not None else cfg.min_stop_atr,
               "rr": opts.rr if opts.rr is not None else cfg.min_reward_risk + 0.5,
               "scan_min_score": cfg.scan_min_score, "market_filter": cfg.market_filter}
    folds = []
    for k in range(1, segments):
        train, test = (cuts[0], cuts[k]), (cuts[k], cuts[k + 1])
        log(f"  fold {k}/{segments - 1}: tuning {len(combos)} combinations on {str(train[0])[:10]} -> "
            f"{str(train[1])[:10]}, testing on {str(test[0])[:10]} -> {str(test[1])[:10]}")
        scored = []
        for c in combos:
            s = _run_combo(cfg, prep, opts, c, train)
            if s["trades"] >= min_trades:
                scored.append((s["total_return_pct"], c, s))
        period = {"train_period": [str(x) for x in train], "test_period": [str(x) for x in test]}
        if not scored:
            folds.append({**period, "chosen": None,
                          "note": f"no combination made {min_trades}+ trades on the tuning period"})
            continue
        scored.sort(key=lambda x: x[0], reverse=True)
        best_ret, best, _ = scored[0]
        oos = _run_combo(cfg, prep, opts, best, test)
        base = _run_combo(cfg, prep, opts, current, test)
        folds.append({**period, "chosen": best, "train_return_pct": best_ret,
                      "test": _row(best, oos), "current_settings_test": _row(current, base)})
    def chain(key):
        vals = [f[key]["return_pct"] for f in folds if f.get("chosen")]
        return round((np.prod([1 + v / 100 for v in vals]) - 1) * 100, 3) if vals else None

    return {"segments": segments, "combinations": len(combos), "grid": {k: list(v) for k, v in grid.items()},
            "current_settings": current, "folds": folds,
            "out_of_sample_return_pct": chain("test"), "current_settings_return_pct": chain("current_settings_test")}


def full_period_table(cfg, prep, opts, grid=None):
    rows = [_row(c, _run_combo(cfg, prep, opts, c)) for c in _combos(grid or SWEEP_GRID)]
    return sorted(rows, key=lambda r: r["return_pct"], reverse=True)


def print_sweep(wf, table):
    print("\n" + "=" * 72)
    print(f" SETTINGS SWEEP  {wf['combinations']} combinations, walk-forward over {wf['segments']} segments")
    print("=" * 72)
    print(" Best on the WHOLE period (in-sample: chosen after seeing the results, so expect worse live):")
    print(f"   {'stop':>5} {'target':>6} {'score':>5} {'filter':>6} | {'return':>8} {'max dd':>7} {'trades':>6} "
          f"{'win%':>5} {'PF':>5}")
    for r in table[:8]:
        print(f"   {r['stop_atr']:>4}x {r['rr']:>5}R {r['scan_min_score']:>5} {'on' if r['market_filter'] else 'off':>6} | "
              f"{r['return_pct']:>+7.2f}% {r['max_drawdown_pct']:>6.1f}% {r['trades']:>6} "
              f"{r['win_rate_pct'] if r['win_rate_pct'] is not None else '-':>5} {r['profit_factor'] or '-':>5}")
    print("-" * 72)
    print(" Walk-forward (settings picked on earlier data, then tested on the next unseen segment):")
    for i, f in enumerate(wf["folds"], 1):
        if not f.get("chosen"):
            print(f"   fold {i}: {f['note']}")
            continue
        c, t, b = f["chosen"], f["test"], f["current_settings_test"]
        print(f"   fold {i} ({f['test_period'][0][:10]}): picked stop {c['stop_atr']}x, "
              f"target {c['rr']}R, score >= {c['scan_min_score']}, filter {'on' if c['market_filter'] else 'off'} "
              f"(tuning {f['train_return_pct']:+.2f}%)")
        print(f"            unseen segment: {t['return_pct']:+.2f}% ({t['trades']} trades) | your current settings: "
              f"{b['return_pct']:+.2f}% ({b['trades']} trades)")
    print("-" * 72)
    oos, cur = wf["out_of_sample_return_pct"], wf["current_settings_return_pct"]
    if oos is None:
        print(" No fold had enough trades to choose settings.")
    else:
        print(f" Out-of-sample total, re-tuned each segment: {oos:+.2f}%  | current settings, same segments: {cur:+.2f}%")
        if oos <= 0:
            print(" Re-tuning did not make money on unseen data: no setting in this grid showed an edge here.")
        elif cur is not None and oos > cur:
            print(" Re-tuned settings beat the current ones on unseen data in this period (still no guarantee).")
    print(" Past results do not predict future ones; the AI agents are not replayed.")
    print("=" * 72)


# ----------------------------------------------------------------------------- report
def summarize(trades, curve, start_equity, end_equity, rejects, cfg, info):
    eq = np.array([c["equity"] for c in curve] + [end_equity])
    peak = np.maximum.accumulate(np.concatenate([[start_equity], eq]))[1:]
    max_dd = float(((eq - peak) / peak).min() * 100) if len(eq) else 0.0
    pnl = np.array([t["pnl"] for t in trades]) if trades else np.array([])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    pct = np.array([t["pnl_pct"] for t in trades]) if trades else np.array([])

    def group(key):
        out = {}
        for t in trades:
            g = out.setdefault(t[key], {"trades": 0, "wins": 0, "pnl": 0.0})
            g["trades"] += 1
            g["wins"] += t["pnl"] > 0
            g["pnl"] = round(g["pnl"] + t["pnl"], 4)
        return out

    by_symbol = sorted(group("symbol").items(), key=lambda kv: kv[1]["pnl"])
    return {
        "settings": {"market": cfg.market_type, "timeframe": cfg.timeframe, "higher_timeframe": cfg.higher_timeframe,
                     "loop_minutes": cfg.loop_minutes, "council_candidates": cfg.council_candidates,
                     "scan_min_score": cfg.scan_min_score, "fee_rate_per_side": cfg.trade_fee_rate,
                     "max_position_pct": cfg.max_position_pct,
                     **({"leverage": cfg.leverage, "risk_per_trade_pct": cfg.risk_per_trade_pct} if cfg.is_futures else {}),
                     **info},
        "start_equity": round(start_equity, 4),
        "end_equity": round(end_equity, 4),
        "total_return_pct": round((end_equity / start_equity - 1) * 100, 3),
        "max_drawdown_pct": round(max_dd, 3),
        "trades": len(trades),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 2) if trades else None,
        "avg_win_pct": round(float(pct[pct > 0].mean()), 3) if (pct > 0).any() else None,
        "avg_loss_pct": round(float(pct[pct <= 0].mean()), 3) if (pct <= 0).any() else None,
        "profit_factor": round(float(wins.sum() / -losses.sum()), 3) if len(losses) and losses.sum() < 0 else None,
        "expectancy_per_trade": round(float(pnl.mean()), 4) if trades else None,
        "fees_paid": round(sum(t["fees"] for t in trades), 4),
        "avg_hours_held": round(float(np.mean([t["hours"] for t in trades])), 2) if trades else None,
        "by_exit_reason": group("exit_reason"),
        "by_side": group("side"),
        "worst_symbols": dict(by_symbol[:5]),
        "best_symbols": dict(reversed(by_symbol[-5:])) if by_symbol else {},
        "rejected_by_risk_rules": dict(sorted(rejects.items(), key=lambda kv: -kv[1])[:10]),
    }


def buy_and_hold(data, symbol, start):
    if symbol not in data:
        return None
    c = data[symbol][0]["close"]
    c = c[c.index >= start]
    return round((c.iloc[-1] / c.iloc[0] - 1) * 100, 2) if len(c) > 1 else None


def print_report(s, benchmark=None, bench_symbol=None):
    st = s["settings"]
    q = "USDT"
    print("\n" + "=" * 72)
    print(f" BACKTEST  {st['market'].upper()}  {st['from'][:16]} -> {st['to'][:16]}  ({st['pairs']} pairs)")
    print("=" * 72)
    print(f" Rules     : scan every {st['loop_minutes']} min, top {st['council_candidates']} pair(s) with score >= "
          f"{st['scan_min_score']}, stop {st['stop_atr']}x ATR, target {st['rr']}R after fees, "
          f"fee {st['fee_rate_per_side']:.3%}/side, market filter {'on' if st['market_filter'] else 'off'}")
    print(f" Equity    : {s['start_equity']:.2f} -> {s['end_equity']:.2f} {q}  ({s['total_return_pct']:+.2f}%)")
    print(f" Max drawdown: {s['max_drawdown_pct']:.2f}%")
    if s.get("drawdown_pause"):
        print(f" Drawdown limit ({st['max_drawdown_limit_pct']:.0%}) paused new trades from {s['drawdown_pause']['time'][:16]}")
    if benchmark is not None:
        print(f" Buy & hold {bench_symbol} over the same period: {benchmark:+.2f}%")
    print(f" Trades    : {s['trades']}  | win rate {s['win_rate_pct']}%  | avg win {s['avg_win_pct']}%  "
          f"| avg loss {s['avg_loss_pct']}%  (of position cost)")
    print(f" Profit factor: {s['profit_factor']}  | expectancy {s['expectancy_per_trade']} {q}/trade  "
          f"| fees paid {s['fees_paid']:.2f} {q}  | avg hold {s['avg_hours_held']} h")
    print(" Exits     : " + ", ".join(f"{k} {v['trades']} ({v['pnl']:+.2f})" for k, v in s["by_exit_reason"].items()))
    if len(s["by_side"]) > 1:
        print(" Sides     : " + ", ".join(f"{k} {v['trades']} trades, {v['wins']} wins, {v['pnl']:+.2f}"
                                          for k, v in s["by_side"].items()))
    if s["best_symbols"]:
        print(" Best pairs: " + ", ".join(f"{k} {v['pnl']:+.2f}" for k, v in s["best_symbols"].items()))
        print(" Worst     : " + ", ".join(f"{k} {v['pnl']:+.2f}" for k, v in s["worst_symbols"].items()))
    if s["rejected_by_risk_rules"]:
        print(" Refused by the risk rules:")
        for k, v in s["rejected_by_risk_rules"].items():
            print(f"   {v:>5} x {k}")
    print("-" * 72)
    if not s["trades"]:
        print(" No trades: the scanner found nothing above the minimum score that passed the risk rules.")
    else:
        made = "MADE" if s["end_equity"] > s["start_equity"] else "LOST"
        print(f" Result: this rule set {made} money over this period after fees.")
    print(" Limits: the AI agents are not replayed (entries are the scanner's top picks with mechanical")
    print(" stops/targets); pairs are today's liquid ones (survivorship bias); funding, order minimums and")
    print(" early exits by the Judge are not modelled. Past results do not predict future ones.")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=60, help="days of history to replay (default 60)")
    ap.add_argument("--pairs", type=int, default=20, help="most liquid pairs to include (default 20)")
    ap.add_argument("--symbols", help="comma-separated pairs instead of the most liquid ones, e.g. BTC/USDT,ETH/USDT")
    ap.add_argument("--market", choices=("spot", "futures"), help="override MARKET_TYPE")
    ap.add_argument("--rr", type=float, help="target in R after fees (default MIN_REWARD_RISK + 0.5)")
    ap.add_argument("--stop-atr", type=float, help="stop distance in ATRs (default MIN_STOP_ATR)")
    ap.add_argument("--min-score", type=float, help="minimum scanner score (default SCAN_MIN_SCORE)")
    ap.add_argument("--market-filter", action="store_true", help="turn MARKET_FILTER on for this run")
    ap.add_argument("--slippage", type=float, default=0.0005, help="fraction lost on market fills (default 0.0005)")
    ap.add_argument("--balance", type=float, help="starting balance (default PAPER_START_BALANCE)")
    ap.add_argument("--sweep", action="store_true", help="try many settings with walk-forward testing")
    ap.add_argument("--segments", type=int, default=4, help="walk-forward segments for --sweep (default 4)")
    ap.add_argument("--refresh", action="store_true", help="download candles again instead of using the cache")
    ap.add_argument("--compare", action="store_true", help="test every idea alone against the baseline")
    ap.add_argument("--entries", action="store_true", help="test the entry rules against random entries")
    ap.add_argument("--entry", choices=tuple(ENTRY_RULES), default="scanner", help="entry rule (default scanner)")
    ap.add_argument("--until", help="last day of the test, YYYY-MM-DD (default now): check another period")
    ap.add_argument("--timeframe", help="lower timeframe, e.g. 4h (idea 4); the higher one becomes 1d")
    g = ap.add_argument_group("trade management and ideas (all off by default)")
    g.add_argument("--breakeven-r", type=float, help="stop to entry+fees once the trade is +N R")
    g.add_argument("--trail-atr", type=float, help="trail the stop N ATRs behind the best price")
    g.add_argument("--max-hold-hours", type=float, help="time stop")
    g.add_argument("--partial-r", type=float, default=0.0, help="close --partial-frac of the position at +N R")
    g.add_argument("--partial-frac", type=float, default=0.5)
    g.add_argument("--maker-entry", action="store_true", help="limit (maker) entries: maker fee, no slippage")
    g.add_argument("--bnb-discount", type=float, default=0.0, help="fee discount, e.g. 0.25 (spot) or 0.10 (futures)")
    g.add_argument("--range-mode", action="store_true", help="also trade sideways-market mean reversion")
    g.add_argument("--loss-streak", type=int, help="after N losses in a row size new trades x0.5")
    g.add_argument("--max-correlated", type=int, help="max open same-side positions that correlate > 0.7")
    g.add_argument("--avg-adds", type=int, default=0, help="AVERAGING DOWN: up to N adds, exit at break-even")
    g.add_argument("--avg-step-atr", type=float, default=1.0, help="adds every N ATRs against the position")
    g.add_argument("--avg-mult", type=float, default=1.0, help="each add is N x the previous one")
    args = ap.parse_args()

    cfg = Config()
    if args.market:
        cfg = dataclasses.replace(cfg, market_type=args.market)
    if args.market_filter:
        cfg = dataclasses.replace(cfg, market_filter=True)
    if args.min_score is not None:
        cfg = dataclasses.replace(cfg, scan_min_score=args.min_score)
    if args.timeframe:
        cfg = dataclasses.replace(cfg, timeframe=args.timeframe,
                                  higher_timeframe="1d" if tf_ms(args.timeframe) < 86_400_000 else "1w")
    if args.loss_streak:
        cfg = dataclasses.replace(cfg, loss_streak_n=args.loss_streak)
    if args.max_correlated:
        cfg = dataclasses.replace(cfg, max_correlated=args.max_correlated)
    end_ms = int(time.time() * 1000) // tf_ms(cfg.timeframe) * tf_ms(cfg.timeframe)
    if args.until:
        end_ms = min(end_ms, int(pd.Timestamp(args.until, tz="UTC").timestamp() * 1000))
    start_ms = end_ms - args.days * 86_400_000
    if args.symbols:
        symbols = [cfg.symbol_for(s.strip().upper()) for s in args.symbols.split(",") if s.strip()]
    else:
        print(f"Finding the {args.pairs} most liquid {cfg.scan_quote} {cfg.market_type} pairs...")
        rows = liquid_pairs(make_data_exchange(cfg), cfg.scan_quote, cfg.scan_min_volume, args.pairs,
                            futures=cfg.is_futures, crypto_only=cfg.scan_crypto_only)
        symbols = [r["symbol"] for r in rows]
    bench = cfg.symbol_for(cfg.market_filter_symbol)
    if bench not in symbols:
        symbols.append(bench)  # market filter + buy-and-hold comparison (also traded, like any listed pair)
    print(f"Downloading {args.days} days of candles for {len(symbols)} pairs (cached in backtest_data/)...")
    data = download(cfg, symbols, start_ms, end_ms, refresh=args.refresh)
    start = pd.Timestamp(start_ms, unit="ms", tz="UTC")
    opts = Options(days=args.days, rr=args.rr, stop_atr=args.stop_atr, slippage=args.slippage,
                   start_balance=args.balance, breakeven_r=args.breakeven_r, trail_atr=args.trail_atr,
                   max_hold_hours=args.max_hold_hours, partial_r=args.partial_r, partial_frac=args.partial_frac,
                   maker_entry=args.maker_entry, bnb_discount=args.bnb_discount, range_mode=args.range_mode,
                   avg_adds=args.avg_adds, avg_step_atr=args.avg_step_atr, avg_mult=args.avg_mult)
    print("Scoring every pair at every scan time (done once)...")
    t0 = time.time()
    prep = prepare(cfg, data, start)
    print(f"  done in {time.time() - t0:.0f}s")
    os.makedirs("backtest_results", exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    if args.entries:
        rows = run_entries(cfg, prep)
        print_entries(rows)
        with open(f"backtest_results/entries_{stamp}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, default=str)
        print(f"Saved backtest_results/entries_{stamp}.json")
        return
    prep = entry_signals(prep, args.entry)

    if args.sweep:
        n = len(_combos(SWEEP_GRID))
        print(f"Sweep: {n} combinations on the whole period, then walk-forward over {args.segments} segments...")
        t0 = time.time()
        table = full_period_table(cfg, prep, opts)
        wf = walk_forward(cfg, prep, opts, segments=args.segments)
        print(f"  done in {time.time() - t0:.0f}s")
        print_sweep(wf, table)
        pd.DataFrame(table).to_csv(f"backtest_results/sweep_{stamp}.csv", index=False)
        with open(f"backtest_results/walkforward_{stamp}.json", "w", encoding="utf-8") as f:
            json.dump(wf, f, indent=2, default=str)
        print(f"Saved backtest_results/sweep_{stamp}.csv, walkforward_{stamp}.json")
        return

    if args.compare:
        rows = run_compare(cfg, prep)
        print_compare(rows)
        with open(f"backtest_results/compare_{stamp}.json", "w", encoding="utf-8") as f:
            json.dump([{"idea": n, "note": note, "whole": s, "halves": h} for n, s, h, note in rows],
                      f, indent=2, default=str)
        print(f"Saved backtest_results/compare_{stamp}.json")
        return

    summary, trades, curve = simulate(cfg, prep, opts)
    summary["buy_and_hold_btc_pct"] = buy_and_hold(data, bench, start)
    print_report(summary, summary["buy_and_hold_btc_pct"], bench)
    pd.DataFrame(trades).to_csv(f"backtest_results/trades_{stamp}.csv", index=False)
    pd.DataFrame(curve).to_csv(f"backtest_results/equity_{stamp}.csv", index=False)
    with open(f"backtest_results/summary_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved backtest_results/trades_{stamp}.csv, equity_{stamp}.csv, summary_{stamp}.json")


if __name__ == "__main__":
    main()
