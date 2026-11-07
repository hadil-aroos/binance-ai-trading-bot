"""News, market context, sentiment and derivatives positioning. All sources are free and keyless.

Sources
- Crypto RSS: CoinDesk, Cointelegraph, Decrypt, The Block, Bitcoin Magazine, CryptoSlate
- Google News RSS: asset-specific search + macro search (Fed, inflation, rates, regulation)
- CoinGecko public API: total market cap, BTC dominance, 24h market change, trending coins
- mempool.space: Bitcoin fees and hashrate trend (BTC only)
- Alternative.me: Crypto Fear & Greed index
- Binance USDT-M futures public data: funding, open interest, long/short ratios, taker buy/sell

Every source is optional: a failing source is skipped, never crashes the bot.
"""
import re
import time
from calendar import timegm
from urllib.parse import quote_plus

import feedparser
import requests

FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss",
    "Decrypt": "https://decrypt.co/feed",
    "The Block": "https://www.theblock.co/rss.xml",
    "Bitcoin Magazine": "https://bitcoinmagazine.com/.rss/full/",
    "CryptoSlate": "https://cryptoslate.com/feed/",
}

ALIASES = {
    "BTC": ["bitcoin", "btc"],
    "ETH": ["ethereum", "eth", "ether"],
    "SOL": ["solana", "sol"],
    "BNB": ["bnb", "binance"],
    "XRP": ["xrp", "ripple"],
    "DOGE": ["dogecoin", "doge"],
    "ADA": ["cardano", "ada"],
}
# Different coins whose names contain the asset's alias
EXCLUDE = {"BTC": ["bitcoin cash", "bitcoin sv", "bitcoin gold"], "ETH": ["ethereum classic"]}
MACRO = ["fed", "fomc", "interest rate", "rate hike", "rate cut", "inflation", "cpi", "jobs report",
         "nasdaq", "treasury", "dollar", "recession", "sec", "etf", "regulation", "tariff",
         "crypto market", "liquidation", "stablecoin", "hack", "exploit"]
GOOGLE_MACRO_QUERY = '("federal reserve" OR inflation OR CPI OR "interest rates" OR "crypto regulation")'

HEADERS = {"User-Agent": "Mozilla/5.0 (binance-ai-bot)"}
TIMEOUT = 10


def _get_json(url, **params):
    r = requests.get(url, params=params or None, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _match(text: str, words) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def _google_feed(query: str) -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(query + ' when:2d')}&hl=en-US&gl=US&ceid=US:en"


def _entries(source, url, per_feed):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        feed = feedparser.parse(resp.content)
    except Exception:
        return []
    out = []
    for e in feed.entries[:per_feed]:
        title = (e.get("title") or "").strip()
        src = source
        if source.startswith("Google"):  # Google titles look like "Headline - Publisher"
            head, sep, publisher = title.rpartition(" - ")
            if sep and head:
                title, src = head, f"{publisher} (via Google News)"
        published = e.get("published_parsed") or e.get("updated_parsed")
        out.append((src, title, timegm(published) if published else None, source))
    return out


_NAME_CACHE = {}


def _coin_lookup(base: str):
    """(name, coingecko id) for a ticker via CoinGecko search, most valuable match wins."""
    base = re.sub(r"^(1000+|1M)(?=[A-Z])", "", base.upper())  # 1000PEPE -> PEPE
    if base not in _NAME_CACHE:
        found = (None, None)
        try:
            coins = _get_json("https://api.coingecko.com/api/v3/search", query=base).get("coins", [])
            same = [c for c in coins if str(c.get("symbol", "")).upper() == base]
            same.sort(key=lambda c: c.get("market_cap_rank") or 10**9)
            if same:
                found = (same[0].get("name"), same[0].get("id"))
        except Exception:
            pass
        _NAME_CACHE[base] = found
    return _NAME_CACHE[base]


def coin_name(base: str):
    """Full coin name for a ticker (e.g. OP -> Optimism)."""
    return _coin_lookup(base)[0]


def coin_id(base: str):
    return _coin_lookup(base)[1]


def asset_words(base: str) -> list:
    """Words that identify the asset in a headline. Very short tickers (OP, AI...) are too ambiguous alone."""
    if base.upper() in ALIASES:
        return ALIASES[base.upper()]
    words = []
    name = coin_name(base)
    if name:
        words.append(name.lower())
    if len(base) >= 3:
        words.append(base.lower())
    return words or [base.lower()]


def fetch_headlines(base: str, limit: int = 30, max_age_hours: int = 48) -> list:
    words = asset_words(base)
    asset_query = " OR ".join(f'"{w}"' for w in words if len(w) > 3) or base
    sources = [(name, url, 40) for name, url in FEEDS.items()]
    sources += [("Google News asset", _google_feed(f"({asset_query}) crypto"), 40),
                ("Google News macro", _google_feed(GOOGLE_MACRO_QUERY), 25)]

    items, seen = [], set()
    now = time.time()
    for name, url, per_feed in sources:
        for src, title, ts, feed_name in _entries(name, url, per_feed):
            if not title or (ts and now - ts > max_age_hours * 3600):
                continue
            key = re.sub(r"[^a-z0-9]", "", title.lower())[:80]
            if key in seen:
                continue
            low = title.lower()
            if _match(low, EXCLUDE.get(base.upper(), [])):
                continue
            if _match(low, words):
                relevance = "asset"
            elif _match(low, MACRO) or feed_name == "Google News macro":
                relevance = "macro"
            else:
                continue
            seen.add(key)
            items.append({"source": src, "title": title, "relevance": relevance,
                          "hours_ago": round((now - ts) / 3600, 1) if ts else None})
    items.sort(key=lambda x: (x["hours_ago"] is None, x["hours_ago"] or 0))
    asset = [i for i in items if i["relevance"] == "asset"]
    macro = [i for i in items if i["relevance"] == "macro"]
    # keep a mix so macro news is never crowded out by asset headlines
    return (asset[: limit * 2 // 3] + macro[: limit - min(len(asset), limit * 2 // 3)])[:limit]


def fear_and_greed() -> dict:
    try:
        data = _get_json("https://api.alternative.me/fng/", limit=7)["data"]
        return {
            "today": {"value": int(data[0]["value"]), "label": data[0]["value_classification"]},
            "last_7_days": [int(d["value"]) for d in data],
        }
    except Exception as exc:
        return {"error": str(exc)}


def market_context(base: str) -> dict:
    """Whole-market backdrop from CoinGecko (free public API)."""
    out = {}
    try:
        g = _get_json("https://api.coingecko.com/api/v3/global")["data"]
        out["total_market_cap_usd"] = round(g["total_market_cap"]["usd"])
        out["market_cap_change_24h_pct"] = round(g["market_cap_change_percentage_24h_usd"], 2)
        out["btc_dominance_pct"] = round(g["market_cap_percentage"]["btc"], 2)
        out["eth_dominance_pct"] = round(g["market_cap_percentage"].get("eth", 0), 2)
    except Exception:
        pass
    try:
        t = _get_json("https://api.coingecko.com/api/v3/search/trending")
        out["trending_coins"] = [c["item"]["symbol"] for c in t.get("coins", [])[:10]]
        out["asset_is_trending"] = base.upper() in out["trending_coins"]
    except Exception:
        pass
    return out or {"error": "CoinGecko unavailable"}


def bitcoin_onchain() -> dict:
    """Bitcoin network health from mempool.space (free)."""
    out = {}
    try:
        out["fees_sat_vb"] = _get_json("https://mempool.space/api/v1/fees/recommended")
    except Exception:
        pass
    try:
        h = _get_json("https://mempool.space/api/v1/mining/hashrate/1m")["hashrates"]
        if len(h) >= 2:
            first, last = h[0]["avgHashrate"], h[-1]["avgHashrate"]
            out["hashrate_change_1m_pct"] = round((last - first) / first * 100, 2)
    except Exception:
        pass
    return out or {"error": "mempool.space unavailable"}


def derivatives_positioning(raw_symbol: str) -> dict:
    """Binance USDT-M futures positioning (public endpoints)."""
    out = {}
    base = "https://fapi.binance.com"
    try:
        p = _get_json(f"{base}/fapi/v1/premiumIndex", symbol=raw_symbol)
        out["funding_rate_pct"] = round(float(p["lastFundingRate"]) * 100, 4)
        out["mark_price"] = float(p["markPrice"])
    except Exception:
        pass
    try:
        oi = _get_json(f"{base}/futures/data/openInterestHist", symbol=raw_symbol, period="1h", limit=24)
        if isinstance(oi, list) and len(oi) >= 2:
            first, last = float(oi[0]["sumOpenInterestValue"]), float(oi[-1]["sumOpenInterestValue"])
            out["open_interest_usd"] = round(last)
            out["open_interest_change_24h_pct"] = round((last - first) / first * 100, 2)
    except Exception:
        pass
    try:
        ls = _get_json(f"{base}/futures/data/globalLongShortAccountRatio", symbol=raw_symbol, period="1h", limit=1)
        if isinstance(ls, list) and ls:
            out["long_short_account_ratio_all"] = float(ls[0]["longShortRatio"])
    except Exception:
        pass
    try:
        tt = _get_json(f"{base}/futures/data/topLongShortPositionRatio", symbol=raw_symbol, period="1h", limit=1)
        if isinstance(tt, list) and tt:
            out["long_short_position_ratio_top_traders"] = float(tt[0]["longShortRatio"])
    except Exception:
        pass
    try:
        tk = _get_json(f"{base}/futures/data/takerlongshortRatio", symbol=raw_symbol, period="1h", limit=6)
        if isinstance(tk, list) and tk:
            out["taker_buy_sell_ratio_last_6h"] = [round(float(x["buySellRatio"]), 3) for x in tk]
    except Exception:
        pass
    return out or {"error": "no futures data for this symbol"}


def build_news_report(cfg) -> dict:
    from social import _clean_base, social_report
    base = _clean_base(cfg.base_asset)
    name = coin_name(base) if base not in ALIASES else ALIASES[base][0].title()
    headlines = fetch_headlines(base)
    context = market_context(base)
    report = {
        "asset": {"ticker": cfg.base_asset, "name": name},
        "headlines": headlines,
        "fear_and_greed_index": fear_and_greed(),
        "market_context": context,
        "derivatives": derivatives_positioning(cfg.raw_symbol),
        "social": social_report(cfg, base, headlines, context, name=name, coin_id=coin_id(base)),
    }
    if cfg.base_asset.upper() == "BTC":
        report["bitcoin_onchain"] = bitcoin_onchain()
    return report
