"""Breakout strategy (python main.py --strategy breakout): mechanical, no AI calls, PAPER ONLY for now.

    entry   the first hourly close above the highest high of the previous 20 days -> long
            the first hourly close below the lowest low of the previous 20 days   -> short
    stop    1.5 x ATR (never less than MIN_STOP_ATR), then trailed 3 x ATR behind the best price
    target  10R, so in practice the trailing stop ends the trade
    size    the normal RiskManager: every risk limit applies, nothing is relaxed

This is the rule `backtest.py --entries` tested ("breakout", "trail 3 ATR", 1h futures, 20 most liquid pairs).
The backtest imports `breakout_strength` from here, so both use the same code. Do not tune these numbers on
the backtest periods: the point of paper trading is to judge the rule unchanged on data it has never seen.
"""
import time

import numpy as np
import pandas as pd

from market_data import add_indicators, fetch_ohlcv
from scanner import liquid_pairs

PAIRS = 20                # most liquid perpetuals, as in the backtest
LOOKBACK_DAYS = 20
STOP_ATR = 1.5
TRAIL_ATR = 3.0
TARGET_R = 10.0
MAX_CANDIDATES = 3        # strongest signals per candle that go to the risk rules, as in the backtest
MAX_LATE_MINUTES = 10     # the test entered at the candle's close: a signal seen later than this is skipped
MIN_DAILY_CANDLES = 60    # skip pairs listed only recently, as in the backtest
HOUR_MS = 3_600_000


def breakout_strength(ltf, per_day, side):
    """How far each candle closed beyond the 20-day range, NaN unless it is the FIRST close beyond it."""
    c, n, up = ltf["close"], LOOKBACK_DAYS * per_day, side == "long"
    level = (ltf["high"].rolling(n).max() if up else ltf["low"].rolling(n).min()).shift(1)
    beyond = (c > level) if up else (c < level)
    return (c / level - 1).abs().where(beyond & ~beyond.shift(1, fill_value=False))


def find_signals(ex, cfg, now_ms=None, log=print):
    """Signals on the hourly candle that has just closed: (candle close time in ms, [signal, ...] best first,
    number of pairs checked)."""
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    closed_at = now_ms // HOUR_MS * HOUR_MS
    sides = ("long", "short") if cfg.allow_shorts else ("long",)
    out, checked = [], 0
    for p in liquid_pairs(ex, cfg.scan_quote, cfg.scan_min_volume, PAIRS, futures=True,
                          crypto_only=cfg.scan_crypto_only):
        sym = p["symbol"]
        try:
            raw = fetch_ohlcv(ex, sym, "1h", limit=750)
            open_ms = raw.index.as_unit("ms").asi8
            raw = raw[open_ms + HOUR_MS <= closed_at]            # closed candles only
            if len(raw) < LOOKBACK_DAYS * 24 + 2 or raw.index.as_unit("ms").asi8[-1] + HOUR_MS != closed_at:
                continue                                         # too new, or the last candle is missing
            checked += 1
            hits = [(side, float(s)) for side in sides
                    if not np.isnan(s := breakout_strength(raw, 24, side).iloc[-1])]
            if not hits:
                continue
            if len(fetch_ohlcv(ex, sym, "1d", limit=MIN_DAILY_CANDLES + 1)) <= MIN_DAILY_CANDLES:
                continue
            last = add_indicators(raw).iloc[-1]
            side, strength = hits[0]
            out.append({"symbol": sym, "side": side, "strength": strength, "close": float(last["close"]),
                        "atr_pct": float(last["atr"] / last["close"] * 100), "rsi14": float(last["rsi"]),
                        "change_24h_pct": float((raw["close"].iloc[-1] / raw["close"].iloc[-25] - 1) * 100)})
        except Exception as exc:
            log(f"breakout: skipped {sym}: {type(exc).__name__}: {exc}")
    out.sort(key=lambda s: s["strength"], reverse=True)
    return closed_at, out, checked


def decision_for(signal, price, cfg):
    """The order the rule asks for at `price`, in the Judge's format, for RiskManager.check."""
    d = 1 if signal["side"] == "long" else -1
    fee = cfg.trade_fee_rate
    stop = max(STOP_ATR, cfg.min_stop_atr) * signal["atr_pct"] / 100
    target = TARGET_R * (stop + 2 * fee) + 2 * fee
    return {"action": "BUY" if d == 1 else "SHORT", "confidence": 1.0, "position_size_pct": cfg.max_position_pct,
            "risk_pct": cfg.risk_per_trade_pct, "leverage": cfg.leverage,
            "stop_loss": price * (1 - d * stop), "take_profit": price * (1 + d * target),
            "reasoning": (f"Breakout rule (no AI): first hourly close {'above the 20-day high' if d == 1 else 'below the 20-day low'}"
                          f" by {signal['strength']:.2%}; stop {stop:.2%}, then trailed {TRAIL_ATR:g} ATR")}


def iso(ms):
    return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()
