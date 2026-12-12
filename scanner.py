"""Market scanner: ranks every liquid Binance pair for LONG (and, in futures mode, SHORT) setups,
without any AI calls.

The scanner is only a pre-filter. It picks which pairs are worth the council's time (each council
meeting costs 5 AI calls); the agents, the Judge and the RiskManager still make the actual decision.

Scoring (long-only, closed candles):
- trend on the higher and lower timeframe (price vs EMA50/EMA200)
- momentum (RSI zone, MACD vs signal, recent MACD cross)
- pullback to a rising EMA20/EMA50 inside an uptrend (good entry) vs extended far above (chasing)
- volume confirmation, rule-based candle/structure patterns
- volatility that a stop within MAX_STOP_LOSS_PCT can survive
"""
import re
import time

import numpy as np

from market_data import _r, add_indicators, detect_patterns, fetch_ohlcv

# Stablecoins, fiat and wrapped/pegged assets: no trend to trade against USDT
EXCLUDED_BASES = {
    "USDT", "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "PAX", "USDD", "USDE", "USDS", "PYUSD",
    "XUSD", "BFUSD", "AEUR", "EUR", "EURI", "GBP", "TRY", "BRL", "ARS", "JPY", "AUD", "RUB", "UAH",
    "ZAR", "PLN", "RON", "MXN", "COP", "CZK", "IDRT", "BIDR", "BVND", "NGN", "PAXG", "XAUT",
    "WBTC", "WBETH", "BETH", "STETH", "USD1", "RLUSD", "U",
}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")

BULLISH_WORDS = ("bullish", "golden", "higher highs", "three green", "hammer", "close above upper")
BEARISH_WORDS = ("bearish", "death", "lower highs", "three red", "shooting", "close below lower")


def liquid_pairs(ex, quote="USDT", min_quote_volume=20_000_000, top_n=60, futures=False, crypto_only=True):
    """Active spot pairs (or USDT-M perpetuals when futures=True) quoted in `quote`, by 24h volume."""
    ex.load_markets()
    tickers = ex.fetch_tickers()
    rows = []
    for sym, t in tickers.items():
        m = ex.markets.get(sym)
        if not m or not m.get("active", True) or m.get("quote") != quote:
            continue
        if futures:
            if not (m.get("swap") and m.get("linear") and m.get("settle") == quote):
                continue  # perpetual USDT-margined contracts only (no dated futures)
            # Binance also lists stock, commodity, index and pre-market perpetuals; the news analyst
            # only follows crypto, so those are skipped unless SCAN_CRYPTO_ONLY=false
            if crypto_only and (m.get("info") or {}).get("underlyingType", "COIN") != "COIN":
                continue
        elif not m.get("spot"):
            continue
        base = m.get("base", "")
        if base in EXCLUDED_BASES or (base.endswith(LEVERAGED_SUFFIXES) and len(base) > 4):
            continue
        qv = t.get("quoteVolume") or 0
        if qv < min_quote_volume or not t.get("last"):
            continue
        rows.append({"symbol": sym, "base": base, "price": t["last"], "quote_volume_24h": qv,
                     "change_24h_pct": t.get("percentage")})
    rows.sort(key=lambda r: r["quote_volume_24h"], reverse=True)
    return rows[:top_n]


def _trend(row):
    c, e50, e200 = row["close"], row["ema50"], row["ema200"]
    if c > e50 > e200:
        return 1
    if c < e50 < e200:
        return -1
    return 0


def market_regime(htf):
    """'up' / 'down' / 'mixed' for a market-leader pair (e.g. BTC) from its CLOSED higher-TF candles with
    indicators: up = price > EMA50 > EMA200, down = price < EMA50 < EMA200."""
    if htf is None or len(htf) < 60 or np.isnan(htf["ema200"].iloc[-1]):
        return None
    return {1: "up", -1: "down", 0: "mixed"}[_trend(htf.iloc[-1])]


def range_setup(ltf, htf):
    """RANGE mode (mean reversion), the opposite of the trend scanner: in a sideways market buy a stretch to
    the lower Bollinger band with RSI < 35 and target the middle band. Returns (score, target) or (0, None).
    Only when BOTH timeframes are mixed (no trend): in a real downtrend a 'cheap' price keeps getting cheaper."""
    lr, hr = ltf.iloc[-1], htf.iloc[-1]
    if _trend(hr) != 0 or _trend(lr) != 0 or np.isnan(lr["bb_lower"]):
        return 0.0, None
    if lr["rsi"] >= 35 or lr["close"] > lr["bb_lower"] * 1.002:
        return 0.0, None
    return round(3.0 + (35 - lr["rsi"]) / 10, 2), float(lr["bb_mid"])


def score_pair(ltf, htf, change_24h, max_stop_pct, chase_pct=15.0, min_stop_atr=1.2):
    """Return (score, reasons, facts) for a long setup. Higher = better long candidate."""
    score, why = 0.0, []
    lr, hr = ltf.iloc[-1], htf.iloc[-1]

    ht, lt = _trend(hr), _trend(lr)
    score += 2.0 * ht
    why.append({1: "higher-TF uptrend", -1: "higher-TF downtrend", 0: "higher-TF mixed"}[ht])
    score += 1.5 * lt
    why.append({1: "lower-TF uptrend", -1: "lower-TF downtrend", 0: "lower-TF mixed"}[lt])

    rsi = lr["rsi"]
    if 45 <= rsi <= 65:
        score += 1.0
        why.append(f"RSI {rsi:.0f} healthy")
    elif rsi > 75:
        score -= 1.5
        why.append(f"RSI {rsi:.0f} overextended")
    elif rsi < 30:
        why.append(f"RSI {rsi:.0f} oversold")

    if lr["macd"] > lr["macd_signal"] and ltf["macd_hist"].iloc[-1] > ltf["macd_hist"].iloc[-2]:
        score += 1.0
        why.append("MACD above signal and rising")
    elif lr["macd"] < lr["macd_signal"]:
        score -= 0.5

    atr = lr["atr"]
    close = lr["close"]
    if lt >= 0 and ht >= 0 and lr["ema20"] > ltf["ema20"].iloc[-5]:
        if abs(close - lr["ema20"]) <= atr or (close > lr["ema50"] and lr["low"] <= lr["ema20"]):
            score += 1.0
            why.append("pullback to rising EMA20")
    if (close - lr["ema20"]) > 3 * atr:
        score -= 1.0
        why.append("extended far above EMA20")

    vol_ratio = lr["volume"] / lr["vol_sma20"] if lr["vol_sma20"] else 1
    if vol_ratio > 1.5 and close > lr["open"]:
        score += 0.5
        why.append(f"green candle on {vol_ratio:.1f}x volume")

    patterns = detect_patterns(ltf)
    bulls = sum(any(w in p for w in BULLISH_WORDS) for p in patterns)
    bears = sum(any(w in p for w in BEARISH_WORDS) for p in patterns)
    score += 0.5 * (bulls - bears)

    if change_24h is not None and change_24h > chase_pct:
        score -= 2.0
        why.append(f"already +{change_24h:.0f}% in 24h (chasing)")

    atr_pct = atr / close * 100
    # a sane stop is ~1-1.5 ATR below entry; it must fit inside the max stop distance
    if min_stop_atr * atr_pct > max_stop_pct * 100:
        score -= 2.0
        why.append(f"too volatile for a {max_stop_pct:.0%} stop (ATR {atr_pct:.1f}%)")

    facts = {"rsi": _r(rsi), "atr_pct": _r(atr_pct), "volume_vs_avg": _r(vol_ratio),
             "patterns": patterns, "trend_higher_tf": ht, "trend_lower_tf": lt}
    return round(score, 2), why, facts


def invert(df):
    """Mirror a price series (price -> 1/price) so a short setup looks like a long one."""
    out = df[["open", "high", "low", "close", "volume"]].copy()
    out["open"], out["close"] = 1 / df["open"], 1 / df["close"]
    out["high"], out["low"] = 1 / df["low"], 1 / df["high"]
    return out


_SHORT_WORDS = [("uptrend", "@@UP@@"), ("downtrend", "uptrend"), ("@@UP@@", "downtrend"),
                ("rising", "falling"), ("above", "below"), ("green candle", "red candle"),
                ("pullback to", "bounce into"), ("overextended", "stretched to the downside"),
                ("oversold", "overbought"), ("already +", "already -")]


def _short_reasons(reasons):
    out = []
    for r in reasons:
        for a, b in _SHORT_WORDS:
            r = r.replace(a, b)
        out.append(r)
    return out


def scan(ex, cfg, log=print):
    """Rank liquid pairs. Returns a list of dicts, best long candidate first."""
    t0 = time.time()
    futures = getattr(cfg, "is_futures", False)
    shorts = futures and getattr(cfg, "allow_shorts", False)
    pairs = liquid_pairs(ex, cfg.scan_quote, cfg.scan_min_volume, cfg.scan_top_n, futures=futures,
                         crypto_only=getattr(cfg, "scan_crypto_only", True))
    results = []
    for p in pairs:
        try:
            raw_l = fetch_ohlcv(ex, p["symbol"], cfg.timeframe, limit=250)
            raw_h = fetch_ohlcv(ex, p["symbol"], cfg.higher_timeframe, limit=250)
            ltf, htf = add_indicators(raw_l).iloc[:-1], add_indicators(raw_h).iloc[:-1]
            if len(ltf) < 210 or len(htf) < 60 or np.isnan(ltf["ema200"].iloc[-1]):
                continue  # too new to have meaningful EMAs
            max_stop = getattr(cfg, "effective_max_stop_pct", cfg.max_stop_loss_pct)
            extra = {"chase_pct": getattr(cfg, "chase_max_24h_pct", 15.0), "min_stop_atr": getattr(cfg, "min_stop_atr", 1.2)}
            score, why, facts = score_pair(ltf, htf, p["change_24h_pct"], max_stop, **extra)
            direction = "long"
            if shorts:
                chg = p["change_24h_pct"]
                s_score, s_why, s_facts = score_pair(add_indicators(invert(raw_l)).iloc[:-1],
                                                     add_indicators(invert(raw_h)).iloc[:-1],
                                                     -chg if chg is not None else None, max_stop, **extra)
                if s_score > score:
                    # reasons from the mirrored series, but quote the REAL RSI
                    real_rsi = f"RSI {facts['rsi']:.0f}"
                    direction, score = "short", s_score
                    why = [re.sub(r"RSI \d+", real_rsi, r) for r in _short_reasons(s_why)]
            results.append({**p, "direction": direction, "score": score, "reasons": why, **facts,
                            "price": _r(p["price"]), "quote_volume_24h": round(p["quote_volume_24h"])})
        except Exception as exc:
            log(f"scan: skipped {p['symbol']}: {type(exc).__name__}: {exc}")
    results.sort(key=lambda r: r["score"], reverse=True)
    kind = "perpetual futures" if futures else "spot"
    log(f"Scanner: {len(pairs)} liquid {cfg.scan_quote} {kind} pairs checked in {time.time() - t0:.0f}s; top: " +
        ", ".join(f"{r['symbol']} {r['direction'].upper()} {r['score']:+.1f}" for r in results[:5]))
    return results
