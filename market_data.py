"""Market data + technical indicators + simple pattern detection."""
import ccxt
import numpy as np
import pandas as pd


def make_data_exchange(cfg=None):
    """Public Binance mainnet client used only for reading market data (no keys).
    Futures mode reads USDT-M perpetual prices, since those are what the bot trades."""
    if cfg is not None and getattr(cfg, "is_futures", False):
        return ccxt.binanceusdm({"enableRateLimit": True})
    return ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})


def _r(x):
    """Round to 6 significant digits so it works for BTC and for tiny-priced coins."""
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return None
    return float(f"{float(x):.6g}")


def fetch_ohlcv(ex, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["close"]
    for n in (20, 50, 200):
        df[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(100)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    mid = c.rolling(20).mean()
    std = c.rolling(20).std()
    df["bb_mid"], df["bb_upper"], df["bb_lower"] = mid, mid + 2 * std, mid - 2 * std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / mid

    prev_close = c.shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["vol_sma20"] = df["volume"].rolling(20).mean()
    return df


def _crossed(fast: pd.Series, slow: pd.Series, bars: int):
    """Return 'up', 'down' or None if fast crossed slow within the last `bars` candles."""
    diff = (fast - slow).iloc[-(bars + 1):]
    sign = np.sign(diff)
    for i in range(1, len(sign)):
        if sign.iloc[i - 1] <= 0 < sign.iloc[i]:
            return "up"
        if sign.iloc[i - 1] >= 0 > sign.iloc[i]:
            return "down"
    return None


def detect_patterns(df: pd.DataFrame) -> list:
    """Rule-based pattern scan on CLOSED candles. Agents interpret these, not trade on them blindly."""
    out = []
    if len(df) < 60:
        return out
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]

    body = abs(c.iloc[-1] - o.iloc[-1])
    rng = max(h.iloc[-1] - l.iloc[-1], 1e-12)
    upper = h.iloc[-1] - max(c.iloc[-1], o.iloc[-1])
    lower = min(c.iloc[-1], o.iloc[-1]) - l.iloc[-1]
    prev_red = c.iloc[-2] < o.iloc[-2]
    prev_green = c.iloc[-2] > o.iloc[-2]
    green = c.iloc[-1] > o.iloc[-1]
    red = c.iloc[-1] < o.iloc[-1]

    if prev_red and green and c.iloc[-1] >= o.iloc[-2] and o.iloc[-1] <= c.iloc[-2]:
        out.append("bullish engulfing (last candle)")
    if prev_green and red and c.iloc[-1] <= o.iloc[-2] and o.iloc[-1] >= c.iloc[-2]:
        out.append("bearish engulfing (last candle)")
    if body <= 0.1 * rng:
        out.append("doji / indecision (last candle)")
    elif lower >= 2 * body and upper <= body:
        out.append("hammer-shaped candle (bullish if at support after a decline)")
    elif upper >= 2 * body and lower <= body:
        out.append("shooting-star-shaped candle (bearish if at resistance after a rally)")

    last3 = df.iloc[-3:]
    if (last3["close"] > last3["open"]).all() and last3["close"].is_monotonic_increasing:
        out.append("three green candles with rising closes")
    if (last3["close"] < last3["open"]).all() and last3["close"].is_monotonic_decreasing:
        out.append("three red candles with falling closes")

    for fast, slow, label in (("ema20", "ema50", "EMA20/EMA50"), ("ema50", "ema200", "EMA50/EMA200")):
        x = _crossed(df[fast], df[slow], 5)
        if x == "up":
            out.append(f"{label} bullish cross in last 5 candles" + (" (golden cross)" if slow == "ema200" else ""))
        elif x == "down":
            out.append(f"{label} bearish cross in last 5 candles" + (" (death cross)" if slow == "ema200" else ""))

    x = _crossed(df["macd"], df["macd_signal"], 3)
    if x:
        out.append(f"MACD {'bullish' if x == 'up' else 'bearish'} signal-line cross in last 3 candles")

    # Simple RSI divergence: compare the last 14 candles with the 14 before
    a, b = df.iloc[-28:-14], df.iloc[-14:]
    if b["low"].min() < a["low"].min() and b["rsi"].min() > a["rsi"].min():
        out.append("possible bullish RSI divergence (lower price low, higher RSI low)")
    if b["high"].max() > a["high"].max() and b["rsi"].max() < a["rsi"].max():
        out.append("possible bearish RSI divergence (higher price high, lower RSI high)")

    # Market structure over two 20-candle windows
    p, q = df.iloc[-40:-20], df.iloc[-20:]
    if q["high"].max() > p["high"].max() and q["low"].min() > p["low"].min():
        out.append("higher highs and higher lows (uptrend structure)")
    if q["high"].max() < p["high"].max() and q["low"].min() < p["low"].min():
        out.append("lower highs and lower lows (downtrend structure)")

    bw = df["bb_width"].dropna()
    if len(bw) > 120 and bw.iloc[-1] <= bw.iloc[-120:].quantile(0.1):
        out.append("Bollinger squeeze (volatility very low, breakout likely soon)")
    if c.iloc[-1] > df["bb_upper"].iloc[-1]:
        out.append("close above upper Bollinger band")
    if c.iloc[-1] < df["bb_lower"].iloc[-1]:
        out.append("close below lower Bollinger band")

    vol_ratio = df["volume"].iloc[-1] / max(df["vol_sma20"].iloc[-1], 1e-12)
    if vol_ratio > 2:
        out.append(f"volume spike ({vol_ratio:.1f}x 20-candle average)")
    return out


def _tf_summary(df: pd.DataFrame) -> dict:
    r = df.iloc[-1]
    close = r["close"]
    if close > r["ema50"] > r["ema200"]:
        trend = "uptrend (price > EMA50 > EMA200)"
    elif close < r["ema50"] < r["ema200"]:
        trend = "downtrend (price < EMA50 < EMA200)"
    else:
        trend = "mixed / ranging"
    return {
        "last_closed_candle": str(df.index[-1]),
        "close": _r(close),
        "trend": trend,
        "ema20": _r(r["ema20"]), "ema50": _r(r["ema50"]), "ema200": _r(r["ema200"]),
        "rsi14": _r(r["rsi"]),
        "macd": _r(r["macd"]), "macd_signal": _r(r["macd_signal"]), "macd_hist": _r(r["macd_hist"]),
        "bb_upper": _r(r["bb_upper"]), "bb_mid": _r(r["bb_mid"]), "bb_lower": _r(r["bb_lower"]),
        "atr14": _r(r["atr"]), "atr_pct": _r(r["atr"] / close * 100),
        "volume_vs_20avg": _r(r["volume"] / r["vol_sma20"]) if r["vol_sma20"] else None,
        "high_20": _r(df["high"].iloc[-20:].max()), "low_20": _r(df["low"].iloc[-20:].min()),
        "high_50": _r(df["high"].iloc[-50:].max()), "low_50": _r(df["low"].iloc[-50:].min()),
    }


def build_market_report(ex, cfg) -> dict:
    ticker = ex.fetch_ticker(cfg.symbol)
    # drop the still-forming candle so indicators/patterns use closed candles only
    ltf = add_indicators(fetch_ohlcv(ex, cfg.symbol, cfg.timeframe)).iloc[:-1]
    htf = add_indicators(fetch_ohlcv(ex, cfg.symbol, cfg.higher_timeframe)).iloc[:-1]
    recent = [
        {"t": str(i), "o": _r(row.open), "h": _r(row.high), "l": _r(row.low), "c": _r(row.close), "v": _r(row.volume)}
        for i, row in ltf.iloc[-12:].iterrows()
    ]
    return {
        "symbol": cfg.symbol,
        "price": _r(ticker["last"]),
        "change_24h_pct": _r(ticker.get("percentage")),
        "quote_volume_24h": _r(ticker.get("quoteVolume")),
        "indicators": {cfg.timeframe: _tf_summary(ltf), cfg.higher_timeframe: _tf_summary(htf)},
        "patterns": {cfg.timeframe: detect_patterns(ltf), cfg.higher_timeframe: detect_patterns(htf)},
        f"last_12_candles_{cfg.timeframe}": recent,
    }
