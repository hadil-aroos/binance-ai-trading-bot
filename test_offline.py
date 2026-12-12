"""Offline self-test: no network, no API keys, no orders.

    python test_offline.py
"""
import json
import os
import sys
import time
import types

import dotenv

dotenv.load_dotenv = lambda *a, **k: False  # tests use the default settings: never your .env or its API keys

os.environ["MARKET_TYPE"] = "spot"  # tests pick the market explicitly; never inherit it from .env
# older tests check one thing at a time; the newer limits get their own tests below
os.environ.update(JUDGE_SECOND_LOOK="false", MAX_SAME_DIRECTION="10", MAX_NEW_PER_CYCLE="10",
                  NEWS_REUSE_MINUTES="0", TECH_REUSE_MINUTES="0")  # report reuse has its own test

import numpy as np
import pandas as pd

from agents import _parse_json, run_council
from config import Config
from executor import PaperExecutor
from market_data import _tf_summary, add_indicators, detect_patterns
from risk import RiskManager


def fresh_state():
    return {"positions": [], "trades": [], "recent_decisions": [],
            "daily": {"date": "2026-01-01", "realized_pnl": 0.0, "trades": 0, "start_equity": 1000}}


def test_parse_json():
    assert _parse_json('{"a": 1}') == {"a": 1}
    assert _parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _parse_json('Here you go:\n{"a": {"b": 2}}\nThanks') == {"a": {"b": 2}}
    # slips smaller models make: missing commas between fields / objects, trailing commas
    broken = '{\n "a": "x"\n "b": [{"p": 1}\n {"p": 2},],\n "c": 0.4\n "d": true\n}'
    assert _parse_json(broken) == {"a": "x", "b": [{"p": 1}, {"p": 2}], "c": 0.4, "d": True}
    assert _parse_json('{"t": "a, b\\n c", "n": 1,}') == {"t": "a, b\n c", "n": 1}


def test_agent_retries_unreadable_answer():
    from agents import BullAgent

    class Flaky(FakeClient):
        def create(self, **kw):
            self.calls.append(kw["model"])
            text = "not json at all" if len(self.calls) == 1 else '{"thesis": "up", "conviction": 0.6}'
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=text)])
    c = Flaky()
    out = BullAgent(c, "m").run({})
    assert out["conviction"] == 0.6 and len(c.calls) == 2, out


def test_risk():
    cfg = Config()
    rm = RiskManager(cfg)
    st = fresh_state()
    good = {"action": "BUY", "confidence": 0.8, "position_size_pct": 0.05, "stop_loss": 98, "take_profit": 105}
    a, note = rm.check(good, 100, st, 1000)
    assert a["action"] == "BUY" and a["size_pct"] == 0.05, note

    assert rm.check({**good, "confidence": 0.5}, 100, st, 1000)[0]["action"] == "HOLD"
    assert rm.check({**good, "stop_loss": 90}, 100, st, 1000)[0]["action"] == "HOLD"   # stop too wide
    assert rm.check({**good, "take_profit": 101}, 100, st, 1000)[0]["action"] == "HOLD"  # R:R too low
    assert rm.check({**good, "stop_loss": None}, 100, st, 1000)[0]["action"] == "HOLD"
    a, _ = rm.check({**good, "position_size_pct": 50}, 100, st, 1000)  # percent -> capped
    assert a["size_pct"] == cfg.max_position_pct

    st_loss = fresh_state()
    st_loss["daily"]["realized_pnl"] = -40
    assert rm.check(good, 100, st_loss, 960)[0]["action"] == "HOLD"
    st_max = fresh_state()
    st_max["daily"]["trades"] = cfg.max_trades_per_day
    assert rm.check(good, 100, st_max, 1000)[0]["action"] == "HOLD"

    st_pos = fresh_state()
    st_pos["positions"] = [{"symbol": cfg.symbol, "stop_loss": 97, "take_profit": 106, "cost": 50}]
    assert rm.check(good, 100, st_pos, 1000)[0]["action"] == "HOLD"  # already in position
    a, _ = rm.check({"action": "ADJUST_STOP", "stop_loss": 95}, 100, st_pos, 1000)
    assert a["stop_loss"] == 97  # stops never move down
    a, _ = rm.check({"action": "ADJUST_STOP", "stop_loss": 99}, 100, st_pos, 1000)
    assert a["stop_loss"] == 99
    assert rm.check({"action": "CLOSE"}, 100, fresh_state(), 1000)[0]["action"] == "HOLD"

    # several pairs: a different pair is allowed, but max positions and total exposure are enforced
    a, _ = rm.check(good, 100, st_pos, 1000, symbol="ETH/USDT")
    assert a["action"] == "BUY"
    full = fresh_state()
    full["positions"] = [{"symbol": f"X{i}/USDT", "cost": 10} for i in range(cfg.max_open_positions)]
    assert rm.check(good, 100, full, 1000, symbol="ETH/USDT")[0]["action"] == "HOLD"
    heavy = fresh_state()
    heavy["positions"] = [{"symbol": "X/USDT", "cost": 1000 * (cfg.max_total_exposure_pct - 0.02)}]
    a, note = rm.check({**good, "position_size_pct": 0.10}, 100, heavy, 1000, symbol="ETH/USDT")
    assert a["action"] == "BUY" and abs(a["size_pct"] - 0.02) < 1e-9 and "capped" in note, (a, note)
    heavy["positions"][0]["cost"] = 1000 * cfg.max_total_exposure_pct
    assert rm.check(good, 100, heavy, 1000, symbol="ETH/USDT")[0]["action"] == "HOLD"


def synthetic_ohlcv(n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(10, 100, n)}, index=idx)


def test_indicators():
    df = add_indicators(synthetic_ohlcv())
    s = _tf_summary(df)
    assert 0 <= s["rsi14"] <= 100 and s["atr14"] > 0
    assert isinstance(detect_patterns(df), list)
    json.dumps(s)


def test_paper_executor():
    cfg = Config()
    st = fresh_state()
    ex = PaperExecutor(cfg, st, data_ex=None)
    start = ex.quote_balance()
    buy = ex.market_buy(100, 50)
    sell = ex.market_sell(buy["qty"], 50)
    assert abs((start - ex.quote_balance()) - (100 - sell["proceeds"])) < 1e-9
    assert sell["proceeds"] < 100  # fees on both sides


class FakeClient:
    """Mimics anthropic.Anthropic().messages.create with canned agent replies."""

    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, model, max_tokens, system, messages):
        self.calls.append(model)
        if "JUDGE" in system:
            body = {"action": "BUY", "confidence": 0.8, "position_size_pct": 0.05,
                    "stop_loss": 98, "take_profit": 105, "winning_side": "bull", "reasoning": "test → ok"}
        elif "BULL" in system:
            body = {"thesis": "up", "conviction": 0.7}
        elif "BEAR" in system:
            body = {"thesis": "down", "conviction": 0.3}
        else:
            body = {"bias": "neutral", "score": 0, "summary": "fine"}
        text = "```json\n" + json.dumps(body) + "\n```"
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=text)])


def test_council():
    cfg = Config()
    cfg.analyst_model, cfg.judge_model = "analyst-model", "judge-model"
    client = FakeClient()
    market ={"symbol": cfg.symbol, "price": 100, "change_24h_pct": 1.0}
    out = run_council(client, cfg, market, {"headlines": []}, {"position": None})
    assert len(client.calls) == 5
    assert client.calls.count(cfg.judge_model) == 1
    assert out["judge"]["action"] == "BUY"

    class Broken(FakeClient):
        def create(self, **kw):
            raise RuntimeError("boom")
    out = run_council(Broken(), cfg, market, {}, {"position": None})
    assert out["judge"]["action"] == "HOLD" and "error" in out["technical"]


def test_playbooks_loaded():
    from agents import BearAgent, BullAgent, NewsAnalyst
    assert "YOUR PLAYBOOK" in BullAgent(None, "m").full_system
    assert "Bear Advocate Playbook" in BearAgent(None, "m").full_system
    assert "YOUR PLAYBOOK" not in NewsAnalyst(None, "m").full_system


def test_bot_lifecycle_and_dashboard(tmp=None):
    """Full cycle through main.Bot with fake agents, fake prices and temp files; then the dashboard."""
    import os
    import tempfile

    import dashboard
    import main as bot_main

    tmp = tempfile.mkdtemp()
    cfg = Config()
    cfg.mode = "paper"
    cfg.llm_provider, cfg.gemini_api_key = "gemini", "unused-test-key"  # client is replaced below
    cfg.state_file = os.path.join(tmp, "state.json")
    cfg.decisions_file = os.path.join(tmp, "decisions.jsonl")
    cfg.scan_all, cfg.council_candidates, cfg.scan_min_score = True, 2, 2.0
    cfg.max_open_positions, cfg.max_total_exposure_pct = 3, 0.30
    bot = bot_main.Bot(cfg)
    bot.client = FakeClient()
    prices = {"ZEC/USDT": 100.0, "PEPE/USDT": 100.0}
    bot.executor.ex = None  # offline: no market-rule download (rules are tested separately)
    bot.executor.price = lambda symbol=None: prices[symbol]
    bot_main.build_market_report = lambda ex, c: {"symbol": c.symbol, "price": 100, "change_24h_pct": 0}
    bot_main.build_news_report = lambda c: {"headlines": []}
    ranked = [{"symbol": "ZEC/USDT", "score": 5.5, "reasons": ["uptrend"], "change_24h_pct": 1},
              {"symbol": "PEPE/USDT", "score": 4.0, "reasons": ["uptrend"], "change_24h_pct": 1},
              {"symbol": "BTC/USDT", "score": -1.0, "reasons": ["downtrend"], "change_24h_pct": -5}]
    bot_main.scan = lambda ex, c, log=None: list(ranked)

    bot.run_cycle()                       # scanner picks ZEC + PEPE; Judge BUYs both (SL 98, TP 105)
    assert [p["symbol"] for p in bot.positions] == ["ZEC/USDT", "PEPE/USDT"], bot.positions
    pos = bot.position_for("ZEC/USDT")
    assert pos["entry_reason"] == "test → ok" and pos["entry_confidence"] == 0.8
    assert len(bot.client.calls) == 10
    assert abs(bot.executor.quote_balance() - (cfg.paper_start_balance - sum(p["cost"] for p in bot.positions))) < 1e-6

    # next cycle: both held -> each is reviewed, BTC is not debated (score too low)
    bot.client.calls.clear()
    bot.run_cycle()
    assert len(bot.client.calls) == 10 and len(bot.positions) == 2  # BUY on a held pair is rejected

    prices["PEPE/USDT"] = 99.0
    bot.check_exits()                     # nothing hit
    assert len(bot.positions) == 2
    prices["ZEC/USDT"], prices["PEPE/USDT"] = 97.5, 106.0
    bot.check_exits()                     # ZEC stop, PEPE target
    assert bot.positions == []
    by = {t["symbol"]: t for t in bot.state["trades"]}
    assert by["ZEC/USDT"]["exit_reason"] == "stop loss hit" and by["ZEC/USDT"]["pnl"] < 0
    assert by["PEPE/USDT"]["exit_reason"] == "take profit hit" and by["PEPE/USDT"]["pnl"] > 0

    payload = dashboard.build_payload(cfg)
    assert sorted(o["side"] for o in payload["orders"]) == ["BUY", "BUY", "SELL", "SELL"]
    zec = [o for o in payload["orders"] if o["symbol"] == "ZEC/USDT"]
    assert {o["trigger"] for o in zec} == {"Judge", "Stop loss"}
    assert next(o for o in zec if o["side"] == "BUY")["reason"] == "test → ok"
    assert payload["positions"] == [] and payload["stats"]["trades"] == 2
    assert {m["symbol"] for m in payload["meetings"]} == {"ZEC/USDT", "PEPE/USDT"}
    assert payload["last_scan"]["top"][0]["symbol"] == "ZEC/USDT"
    json.dumps(payload, default=str)

    # nothing scores high enough -> council skipped, zero AI calls, logged as scan_only
    bot.client.calls.clear()
    bot_main.scan = lambda ex, c, log=None: [ranked[2]]
    bot.run_cycle()
    assert bot.client.calls == [] and bot.state["positions"] == []
    with open(cfg.decisions_file, encoding="utf-8") as f:
        assert json.loads(f.readlines()[-1])["type"] == "scan_only"
    assert len(dashboard.build_payload(cfg)["meetings"]) == 4  # scan-only rows are not meetings


def test_scanner_scoring():
    from scanner import score_pair
    up = synthetic_ohlcv(seed=3)
    up["close"] = np.linspace(100, 160, len(up)) * (1 + 0.002 * np.sin(np.arange(len(up))))
    up["open"] = up["close"].shift().fillna(up["close"].iloc[0])
    up["high"] = up[["open", "close"]].max(axis=1) * 1.002
    up["low"] = up[["open", "close"]].min(axis=1) * 0.998
    down = up.copy()
    for col in ("open", "high", "low", "close"):
        down[col] = up[col].iloc[::-1].values
    down["high"], down["low"] = down[["high", "low"]].max(axis=1), down[["high", "low"]].min(axis=1)
    s_up, why_up, _ = score_pair(add_indicators(up), add_indicators(up), 2.0, 0.03)
    s_dn, _, _ = score_pair(add_indicators(down), add_indicators(down), -2.0, 0.03)
    assert s_up > s_dn and "higher-TF uptrend" in why_up, (s_up, s_dn, why_up)


def test_gemini_client():
    """Gemini adapter with faked HTTP: parsing, thought parts skipped, retries, quota, agent integration."""
    import llm
    from agents import TechnicalAnalyst

    class Resp:
        def __init__(self, code, body):
            self.status_code, self._body = code, body
            self.text = json.dumps(body)

        def json(self):
            return self._body

    ok = Resp(200, {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": '{"bias": "bullish", "score": 0.4}'}]}}]})
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, json, headers))
        return queue.pop(0)

    real_post, real_sleep = llm.requests.post, llm.time.sleep
    llm.requests.post, llm.time.sleep = fake_post, lambda s: None
    try:
        client = llm.GeminiClient("test-key")
        queue = [Resp(503, {"error": {"message": "overloaded"}}), ok]
        out = TechnicalAnalyst(client, "gemini-flash-latest").run({"market": {}})
        assert out["bias"] == "bullish" and len(calls) == 2, out
        url, body, headers = calls[-1]
        assert url.endswith("/models/gemini-flash-latest:generateContent")
        assert "test-key" not in url and headers["x-goog-api-key"] == "test-key"
        assert "TECHNICAL ANALYST" in body["systemInstruction"]["parts"][0]["text"]
        assert body["generationConfig"]["responseMimeType"] == "application/json"

        calls.clear()
        queue = [Resp(429, {"error": {"message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel"}})]
        out = TechnicalAnalyst(client, "m").run({})
        assert "error" in out and "429" in out["error"] and len(calls) == 1  # no pointless retries

        # overloaded main model -> falls back to the next model
        calls.clear()
        fb = llm.GeminiClient("test-key", fallbacks=["backup-model"])
        busy = Resp(503, {"error": {"message": "high demand"}})
        queue = [busy, busy, ok]
        out = TechnicalAnalyst(fb, "main-model").run({})
        assert out["bias"] == "bullish", out
        assert [c[0].rsplit("/", 1)[1] for c in calls] == ["main-model:generateContent"] * 2 + ["backup-model:generateContent"]
    finally:
        llm.requests.post, llm.time.sleep = real_post, real_sleep


def futures_cfg(**kw):
    import dataclasses
    cfg = dataclasses.replace(Config(), market_type="futures", leverage=3, max_leverage=5, allow_shorts=True,
                              futures_fee_rate=0.0005, maintenance_margin_rate=0.005, paper_start_balance=600,
                              min_leverage=1, risk_based_sizing=False, cooldown_hours=6, require_confluence=True)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_futures_paper_executor():
    from executor import PaperFuturesExecutor
    cfg = futures_cfg()
    st = fresh_state()
    ex = PaperFuturesExecutor(cfg, st, data_ex=None)
    assert ex.quote_balance() == 600

    f = ex.open("ZEC/USDT:USDT", "long", 60, 100.0)          # 60 margin x3 = 180 notional, 1.8 units
    assert abs(f["notional"] - 180) < 1e-9 and abs(f["qty"] - 1.8) < 1e-9
    assert abs(f["liquidation_price"] - 100 * (1 - 1 / 3 + 0.005)) < 1e-9
    assert abs(ex.quote_balance() - (600 - 60 - 0.09)) < 1e-9
    pos = {"symbol": "ZEC/USDT:USDT", "side": "long", "entry_price": 100.0, **f}
    assert abs(ex.position_value(pos, 103) - (60 + 5.4)) < 1e-9
    c = ex.close(pos, 103.0)                                   # +3% move = +9% on margin, minus fees
    assert abs(c["proceeds"] - (60 + 5.4 - 1.8 * 103 * 0.0005)) < 1e-9

    s = ex.open("ETH/USDT:USDT", "short", 60, 100.0)
    short = {"symbol": "ETH/USDT:USDT", "side": "short", "entry_price": 100.0, **s}
    assert s["liquidation_price"] > 100
    assert ex.position_value(short, 97) > 60 > ex.position_value(short, 103)   # shorts win when price falls
    paid = ex.apply_funding(short, 0.0001, 100.0)              # positive funding: shorts RECEIVE
    assert paid < 0 and short["margin"] > 60 and short["funding_paid"] < 0
    assert ex.close(short, 1000.0)["proceeds"] == 0.0         # isolated: never lose more than the margin


def test_futures_risk():
    cfg = futures_cfg()
    rm = RiskManager(cfg)
    st = fresh_state()
    sym = "ZEC/USDT:USDT"
    short = {"action": "SHORT", "confidence": 0.8, "position_size_pct": 0.05, "stop_loss": 102, "take_profit": 95}
    a, note = rm.check(short, 100, st, 600, symbol=sym)
    assert a["action"] == "SHORT" and a["side"] == "short" and "3x" in note, note
    assert rm.check({**short, "stop_loss": 98}, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"   # stop wrong side
    assert rm.check({**short, "take_profit": 105}, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"
    assert rm.check({**short, "stop_loss": 104}, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"  # > 3% stop
    assert rm.check({**short, "take_profit": 98}, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"  # R:R 1.0
    long = {**short, "action": "BUY", "stop_loss": 98, "take_profit": 105}
    assert rm.check(long, 100, st, 600, symbol=sym)[0]["side"] == "long"

    # shorts are refused in spot mode or when switched off
    assert RiskManager(futures_cfg(market_type="spot")).check(short, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"
    assert RiskManager(futures_cfg(allow_shorts=False)).check(short, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"
    # leverage outside the cap, or a stop too close to liquidation, is refused
    assert RiskManager(futures_cfg(leverage=10)).check(short, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"
    hi = futures_cfg(leverage=25, max_leverage=25)               # liquidation ~3.5% away, stop 2% >= half of it
    a, note = RiskManager(hi).check(short, 100, st, 600, symbol=sym)
    assert a["action"] == "HOLD" and "liquidation" in note, note

    # at 20x the Judge is told the tighter stop cap the liquidation check implies
    c20 = futures_cfg(leverage=20, max_leverage=20)
    assert abs(c20.effective_max_stop_pct - 0.5 * 0.045 * 0.98) < 1e-9
    assert c20.risk_rules()["max_stop_loss_distance_pct"] < 0.0225
    tight = {**short, "stop_loss": 102.1, "take_profit": 95}          # 2.1% stop, R:R 2.4
    assert RiskManager(c20).check(tight, 100, st, 600, symbol=sym)[0]["action"] == "SHORT"
    wide = {**short, "stop_loss": 102.5, "take_profit": 95}           # 2.5% stop: too close to liquidation
    assert RiskManager(c20).check(wide, 100, st, 600, symbol=sym)[0]["action"] == "HOLD"

    # a short's stop only moves DOWN (in its favour) and must stay above price
    st["positions"] = [{"symbol": sym, "side": "short", "stop_loss": 102, "take_profit": 95, "cost": 30}]
    assert rm.check({"action": "ADJUST_STOP", "stop_loss": 103}, 100, st, 600, symbol=sym)[0]["stop_loss"] == 102
    assert rm.check({"action": "ADJUST_STOP", "stop_loss": 99}, 100, st, 600, symbol=sym)[0]["stop_loss"] == 102
    assert rm.check({"action": "ADJUST_STOP", "stop_loss": 101}, 100, st, 600, symbol=sym)[0]["stop_loss"] == 101
    assert rm.check({"action": "CLOSE"}, 100, st, 600, symbol=sym)[0]["action"] == "CLOSE"


class ShortClient(FakeClient):
    def create(self, model, max_tokens, system, messages):
        self.calls.append(model)
        if "JUDGE" in system:
            assert "FUTURES MODE" in system
            body = {"action": "SHORT", "side": "short", "confidence": 0.8, "position_size_pct": 0.05,
                    "stop_loss": 102, "take_profit": 95, "winning_side": "bear", "reasoning": "breakdown retest"}
        else:
            body = {"bias": "bearish", "score": -0.6, "summary": "down", "thesis": "down", "conviction": 0.7}
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(body))])


def test_futures_bot_short_lifecycle():
    import tempfile

    import dashboard
    import main as bot_main

    tmp = tempfile.mkdtemp()
    cfg = futures_cfg(mode="paper", llm_provider="gemini", gemini_api_key="unused",
                      state_file=os.path.join(tmp, "state.json"), decisions_file=os.path.join(tmp, "d.jsonl"),
                      scan_all=True, council_candidates=1, scan_min_score=2.0, max_open_positions=3)
    bot = bot_main.Bot(cfg)
    bot.client = ShortClient()
    bot.executor.ex = None  # offline: no market-rule download (rules are tested separately)
    sym = "ZEC/USDT:USDT"
    prices = {sym: 100.0}
    bot.executor.price = lambda symbol=None: prices[symbol]
    bot.executor.funding_rate = lambda symbol: 0.0001
    bot_main.build_market_report = lambda ex, c: {"symbol": c.symbol, "price": 100, "change_24h_pct": 0}
    bot_main.build_news_report = lambda c: {"headlines": []}
    bot_main.scan = lambda ex, c, log=None: [{"symbol": sym, "direction": "short", "score": 5.0,
                                               "reasons": ["higher-TF downtrend"], "change_24h_pct": -3}]
    bot.run_cycle()
    pos = bot.position_for(sym)
    assert pos and pos["side"] == "short" and pos["leverage"] == 3 and pos["liquidation_price"] > 130, pos
    assert abs(pos["margin"] - 600 * 0.05) < 1e-6

    pos["next_funding"] = "2000-01-01T00:00:00+00:00"          # funding due -> shorts receive (rate > 0)
    prices[sym] = 99.0
    bot.check_exits()
    assert pos["funding_paid"] < 0 and pos["next_funding"] > "2026"

    prices[sym] = 96.0
    bot.check_exits()                                          # target 95 not reached yet
    assert bot.positions
    prices[sym] = 94.9
    bot.check_exits()                                          # take profit for a short = price falls
    assert not bot.positions
    tr = bot.state["trades"][0]
    assert tr["exit_reason"] == "take profit hit" and tr["pnl"] > 0, tr
    # ~5.1% favourable move x3 leverage on 30 margin, minus fees, plus funding received
    assert 4.0 < tr["pnl"] < 5.0, tr["pnl"]

    payload = dashboard.build_payload(cfg)
    acts = [o["action"] for o in payload["orders"]]
    assert acts == ["close short", "open short"], acts
    assert payload["orders"][1]["side"] == "SELL" and payload["orders"][0]["side"] == "BUY"
    assert payload["market_type"] == "futures" and payload["leverage"] == 3

    # a gap through the stop all the way to liquidation loses the margin, never more
    prices[sym] = 100.0
    bot.state.setdefault("debated", {}).clear()  # same setup was debated a moment ago; allow it again for this check
    bot.run_cycle()
    pos = bot.position_for(sym)
    bal_before = bot.executor.quote_balance()
    prices[sym] = pos["liquidation_price"] + 1
    bot.check_exits()
    tr = bot.state["trades"][-1]
    assert tr["exit_reason"] == "liquidated" and bot.executor.quote_balance() == bal_before
    assert abs(tr["pnl"] + tr["cost"]) < 1e-3  # pnl is stored rounded to 4 decimals


def test_exit_during_meeting_and_watcher():
    """A stop fires while the council debates the same pair: the Judge's CLOSE must not double-close."""
    import tempfile
    import threading
    import time as _time

    import main as bot_main

    tmp = tempfile.mkdtemp()
    cfg = futures_cfg(mode="paper", llm_provider="gemini", gemini_api_key="unused", leverage=20, max_leverage=20,
                      state_file=os.path.join(tmp, "state.json"), decisions_file=os.path.join(tmp, "d.jsonl"),
                      scan_all=False, symbol="ZEC/USDT", check_seconds=0.05)
    bot = bot_main.Bot(cfg)
    sym = "ZEC/USDT:USDT"
    prices = {sym: 100.0}
    bot.executor.ex = None  # offline: no market-rule download (rules are tested separately)
    bot.executor.price = lambda symbol=None: prices[symbol]
    bot_main.build_market_report = lambda ex, c: {"symbol": c.symbol, "price": 100, "change_24h_pct": 0}
    bot_main.build_news_report = lambda c: {"headlines": []}
    bot.open_position({"side": "short", "size_pct": 0.05, "stop_loss": 102, "take_profit": 98,
                       "confidence": 0.8}, 100.0, {}, bot.for_symbol(sym))

    class StopsOutMidMeeting(FakeClient):
        def create(self, model, max_tokens, system, messages):
            if "JUDGE" in system:          # while the Judge "thinks", price spikes through the stop
                prices[sym] = 102.5
                t = threading.Thread(target=bot.check_exits)
                t.start(); t.join()
                body = {"action": "CLOSE", "confidence": 0.7, "reasoning": "thesis broken"}
            else:
                body = {"bias": "neutral", "summary": "x", "thesis": "x", "conviction": 0.5}
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(body))])

    bot.client = StopsOutMidMeeting()
    bot.meet(bot.for_symbol(sym))
    assert bot.positions == [] and len(bot.state["trades"]) == 1
    assert bot.state["trades"][0]["exit_reason"] == "stop loss hit"
    assert "no open position" in bot.state["recent_decisions"][-1]["note"]

    # the watcher thread enforces exits on its own
    bot.open_position({"side": "long", "size_pct": 0.05, "stop_loss": 101, "take_profit": 104,
                       "confidence": 0.8}, 102.5, {}, bot.for_symbol(sym))
    bot._stop = threading.Event()
    w = threading.Thread(target=bot._exit_watcher, daemon=True)
    w.start()
    prices[sym] = 104.5
    for _ in range(100):
        if not bot.positions:
            break
        _time.sleep(0.02)
    bot._stop.set(); w.join(1)
    assert bot.positions == [] and bot.state["trades"][-1]["exit_reason"] == "take profit hit"


# ---------------------------------------------------------------- live-mode code against a fake Binance
import math as _math

import ccxt as _ccxt


class FakeBinanceFutures:
    """Just enough of ccxt.binanceusdm to exercise BinanceFuturesExecutor and the Bot offline."""

    def __init__(self):
        lim = {"amount": {"min": 0.01, "max": 1e6}, "market": {"min": 0.01, "max": 1e5}, "cost": {"min": 5.0}}
        self.markets = {s: {"symbol": s, "limits": lim, "precision": {"amount": 0.01, "price": 0.001}}
                        for s in ("ZEC/USDT:USDT", "ATOM/USDT:USDT", "SOL/USDT:USDT")}
        self.prices = {s: 100.0 for s in self.markets}
        self.positions, self.orders, self.calls = {}, {}, []
        self.fail_triggers, self.max_leverage, self._id = False, 25, 0

    def load_markets(self):
        return self.markets

    def market(self, s):
        return self.markets[s]

    def amount_to_precision(self, s, q):
        return f"{_math.floor(q / 0.01 + 1e-9) * 0.01:.2f}"

    def price_to_precision(self, s, p):
        return f"{round(p / 0.001) * 0.001:.3f}"

    def set_margin_mode(self, mode, s):
        self.calls.append(("margin_mode", mode, s))

    def set_leverage(self, lev, s):
        if lev > self.max_leverage:
            raise _ccxt.BadRequest("Leverage not valid")
        self.calls.append(("leverage", lev, s))

    def _oid(self):
        self._id += 1
        return str(self._id)

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        params = dict(params or {})
        if "stopLossPrice" in params or "takeProfitPrice" in params:
            if self.fail_triggers:
                raise _ccxt.ExchangeError("trigger orders unavailable")
            o = {"id": self._oid(), "symbol": symbol, "side": side, "amount": amount, "params": params,
                 "status": "open"}
            self.orders[o["id"]] = o
            self.calls.append(("trigger", symbol, side, amount, params))
            return o
        px = self.prices[symbol]
        if params.get("reduceOnly"):
            if symbol not in self.positions:
                raise _ccxt.InvalidOrder("ReduceOnly Order is rejected")
            del self.positions[symbol]
        else:
            self.positions[symbol] = {"side": "long" if side == "buy" else "short", "contracts": amount,
                                      "entryPrice": px}
        self.calls.append(("market", symbol, side, amount, params))
        return {"id": self._oid(), "average": px, "filled": amount, "status": "closed"}

    def cancel_order(self, oid, symbol, params=None):
        o = self.orders.get(oid)
        if not o or o["status"] != "open":
            raise _ccxt.OrderNotFound(oid)
        o["status"] = "canceled"
        self.calls.append(("cancel", oid))

    def fetch_order(self, oid, symbol, params=None):
        if oid not in self.orders:
            raise _ccxt.OrderNotFound(oid)
        return self.orders[oid]

    def fetch_positions(self, symbols=None):
        return [{"symbol": s, "side": p["side"], "contracts": p["contracts"], "entryPrice": p["entryPrice"]}
                for s, p in self.positions.items()]

    def fetch_ticker(self, s):
        return {"last": self.prices[s]}

    def fetch_balance(self):
        return {"free": {"USDT": 1000.0}, "total": {"USDT": 1000.0}}

    def fetch_funding_rate(self, s):
        return {"fundingRate": 0.0001}

    def fetch_open_orders(self, symbol=None):
        return [o for o in self.orders.values() if o["status"] == "open"]

    def fire(self, oid, price):
        """Binance triggers a stop/target order: the position is closed on the exchange."""
        o = self.orders[oid]
        o.update(status="closed", average=price)
        self.positions.pop(o["symbol"], None)

    def kinds(self, kind):
        return [c for c in self.calls if c[0] == kind]


def test_order_size_rules():
    from executor import OrderRejected, PaperFuturesExecutor, check_order_limits
    fake = FakeBinanceFutures()
    m = fake.market("ZEC/USDT:USDT")
    check_order_limits(m, 0.05, 200)                      # 10 USDT: fine
    for qty, px, why in ((0.0, 100, "zero"), (0.005, 100000, "minimum 0.01"), (0.02, 100, "below Binance minimum 5"),
                         (2e5, 1, "maximum")):
        try:
            check_order_limits(m, qty, px)
            raise AssertionError(f"accepted {qty}@{px}")
        except OrderRejected as exc:
            assert why.split()[-1] in str(exc), exc

    cfg = futures_cfg(leverage=20, max_leverage=20)
    ex = PaperFuturesExecutor(cfg, fresh_state(), fake)  # paper uses the real pair rules too
    f = ex.open("ZEC/USDT:USDT", "long", 30.0, 123.456)
    assert abs(f["qty"] * 100 - round(f["qty"] * 100)) < 1e-9     # rounded to the 0.01 step
    assert abs(f["notional"] - f["qty"] * 123.456) < 1e-9 and abs(f["margin"] - f["notional"] / 20) < 1e-9
    try:
        ex.open("ZEC/USDT:USDT", "long", 0.2, 100.0)       # 4 USDT notional < 5 minimum
        raise AssertionError("tiny order accepted")
    except OrderRejected:
        pass


def test_live_futures_executor_orders():
    from executor import BinanceFuturesExecutor, OrderRejected
    fake = FakeBinanceFutures()
    cfg = futures_cfg(mode="testnet", leverage=20, max_leverage=20)
    ex = BinanceFuturesExecutor(cfg, exchange=fake)
    sym = "ZEC/USDT:USDT"

    f = ex.open(sym, "short", 30.0, 100.0)                 # 30 margin x20 = 600 notional = 6 ZEC
    assert fake.positions[sym]["side"] == "short" and abs(f["qty"] - 6.0) < 1e-9
    assert ("margin_mode", "isolated", sym) in fake.calls and ("leverage", 20, sym) in fake.calls
    pos = {"symbol": sym, "side": "short", "entry_price": 100.0, "stop_loss": 102.0, "take_profit": 95.0, **f}
    ex.protect(pos)
    trig = fake.kinds("trigger")
    assert len(trig) == 2 and all(t[2] == "buy" and t[4]["reduceOnly"] and t[4]["workingType"] == "MARK_PRICE"
                                  for t in trig)
    assert trig[0][4]["stopLossPrice"] == 102.0 and trig[1][4]["takeProfitPrice"] == 95.0

    old_sl = pos["sl_order_id"]
    ex.update_protection(pos, stop_loss=101.0)             # new stop first, then cancel the old one
    assert fake.orders[old_sl]["status"] == "canceled" and pos["stop_loss"] == 101.0
    assert fake.calls.index(("cancel", old_sl)) > len(fake.calls) - 2

    fake.prices[sym] = 99.0
    c = ex.close(pos, 99.0)                                # normal close: reduce-only market + cancel both
    assert sym not in fake.positions and fake.kinds("market")[-1][4] == {"reduceOnly": True}
    assert all(o["status"] != "open" for o in fake.orders.values())
    assert c["proceeds"] > pos["margin"]                   # short, price fell

    # exchange stop already closed it -> no order sent, fill price taken from the stop order
    f = ex.open(sym, "long", 30.0, 100.0)
    pos = {"symbol": sym, "side": "long", "entry_price": 100.0, "stop_loss": 98.0, "take_profit": 105.0, **f}
    ex.protect(pos)
    fake.fire(pos["sl_order_id"], 97.9)
    n_market = len(fake.kinds("market"))
    c = ex.close(pos, 97.0)
    assert c["already_closed"] == "stop loss" and c["price"] == 97.9 and len(fake.kinds("market")) == n_market
    assert fake.orders[pos.get("tp_order_id") or str(fake._id)]["status"] in ("canceled", "closed")

    # too small, or leverage the pair does not allow: rejected before anything is sent
    n = len(fake.calls)
    for alloc, lev in ((0.1, 20), (30.0, 50)):
        bad = BinanceFuturesExecutor(futures_cfg(mode="testnet", leverage=lev, max_leverage=50), exchange=fake)
        try:
            bad.open("ATOM/USDT:USDT", "long", alloc, 100.0)
            raise AssertionError("bad order accepted")
        except OrderRejected:
            pass
    assert not [c for c in fake.calls[n:] if c[0] in ("market", "trigger")]


def _live_bot(fake, tmp, state=None):
    import main as bot_main
    from executor import BinanceFuturesExecutor
    cfg = futures_cfg(mode="testnet", llm_provider="gemini", gemini_api_key="unused", leverage=20, max_leverage=20,
                      state_file=os.path.join(tmp, "state.json"), decisions_file=os.path.join(tmp, "d.jsonl"),
                      scan_all=False, symbol="ZEC/USDT", binance_api_key="k", binance_api_secret="s")
    if state is not None:
        with open(cfg.state_file, "w") as f:
            json.dump(state, f)
    bot_main.make_executor = lambda c, st, dx: BinanceFuturesExecutor(c, exchange=fake)
    bot_main.build_market_report = lambda ex, c: {"symbol": c.symbol, "price": 100, "change_24h_pct": 0}
    bot_main.build_news_report = lambda c: {"headlines": []}
    return bot_main.Bot(cfg), bot_main


def test_live_bot_protection_failsafe_and_sync():
    import tempfile
    fake = FakeBinanceFutures()
    bot, bot_main = _live_bot(fake, tempfile.mkdtemp())
    sym = "ZEC/USDT:USDT"
    bot.client = ShortClient()

    bot.run_cycle()                                        # Judge SHORTs -> market order + 2 exchange orders
    pos = bot.position_for(sym)
    assert pos and pos["sl_order_id"] and pos["tp_order_id"] and len(fake.kinds("trigger")) == 2

    tp_id = pos["tp_order_id"]
    fake.fire(pos["sl_order_id"], 102.05)                  # Binance's stop fires while the bot is busy
    fake.prices[sym] = 101.0                               # (bot's own price check would not trigger)
    bot.check_exits()
    assert bot.positions == []
    tr = bot.state["trades"][-1]
    assert tr["exit_reason"] == "stop loss hit" and tr["exit_price"] == 102.05 and tr["pnl"] < 0, tr
    assert fake.orders[tp_id]["status"] == "canceled"   # sibling target order cleaned up

    # stop/target orders cannot be placed -> the position is closed immediately, never left unprotected
    fake.prices[sym] = 100.0
    fake.fail_triggers = True
    bot.state["daily"]["realized_pnl"] = 0.0               # (ignore the daily loss limit for this check)
    assert bot.state["cooldowns"][sym] > "2026"            # the loss put ZEC on cooldown...
    bot.state["cooldowns"].clear(); bot.state.setdefault("debated", {}).clear()  # ...lifted here to test the fail-safe
    bot.run_cycle()
    assert bot.positions == [] and sym not in fake.positions
    assert bot.state["trades"][-1]["exit_reason"] == "emergency close"


def test_live_bot_startup_reconcile():
    import tempfile
    fake = FakeBinanceFutures()
    base = {"side": "short", "entry_price": 100.0, "stop_loss": 102.0, "take_profit": 95.0, "cost": 30.3,
            "margin": 30.0, "notional": 600.0, "leverage": 20, "liquidation_price": 104.5, "qty": 6.0}
    # ZEC: still open on Binance, but quantity differs and its stop order is gone
    fake.positions["ZEC/USDT:USDT"] = {"side": "short", "contracts": 5.0, "entryPrice": 100.0}
    tp = fake.create_order("ZEC/USDT:USDT", "market", "buy", 6.0, None, {"takeProfitPrice": 95.0, "reduceOnly": True})
    # ATOM: in state.json but closed on Binance while the bot was down
    # SOL: on Binance but never opened by the bot (manual trade)
    fake.positions["SOL/USDT:USDT"] = {"side": "long", "contracts": 1.0, "entryPrice": 100.0}
    state = {"positions": [{**base, "symbol": "ZEC/USDT:USDT", "sl_order_id": "999", "tp_order_id": tp["id"]},
                           {**base, "symbol": "ATOM/USDT:USDT"}],
             "trades": [], "recent_decisions": [], "paper_balance": 0,
             "daily": {"date": "2026-01-01", "realized_pnl": 0.0, "trades": 0, "start_equity": 600}}
    bot, _ = _live_bot(fake, tempfile.mkdtemp(), state)

    syms = [p["symbol"] for p in bot.positions]
    assert syms == ["ZEC/USDT:USDT"], syms
    zec = bot.positions[0]
    assert zec["qty"] == 5.0                                # taken from Binance
    assert zec["sl_order_id"] != "999" and fake.orders[zec["sl_order_id"]]["params"]["stopLossPrice"] == 102.0
    assert zec["tp_order_id"] == tp["id"]                   # still there, not duplicated
    assert bot.state["trades"][-1]["symbol"] == "ATOM/USDT:USDT"
    assert "while the bot was down" in bot.state["trades"][-1]["exit_reason"]
    assert bot.state["unmanaged_symbols"] == ["SOL/USDT:USDT"]
    assert "SOL/USDT:USDT" not in [p["symbol"] for p in bot.positions]
    long = {"action": "BUY", "confidence": 0.8, "position_size_pct": 0.05, "stop_loss": 98.5, "take_profit": 104}
    a, note = bot.risk.check(long, 100.0, bot.state, 600, symbol="SOL/USDT:USDT")
    assert a["action"] == "HOLD" and "did not open" in note


class FakeBinanceSpot:
    """Just enough of ccxt.binance (spot) to exercise BinanceExecutor's OCO stop/target orders offline."""

    def __init__(self, order_types=("LIMIT", "LIMIT_MAKER", "MARKET", "STOP_LOSS", "STOP_LOSS_LIMIT")):
        lim = {"amount": {"min": 0.01, "max": 1e6}, "market": {"min": 0.01, "max": 1e5}, "cost": {"min": 5.0}}
        self.markets = {s: {"symbol": s, "id": s.replace("/", ""), "base": s.split("/")[0], "quote": "USDT",
                            "limits": lim, "precision": {"amount": 0.01, "price": 0.001},
                            "info": {"orderTypes": list(order_types)}}
                        for s in ("ZEC/USDT", "SOL/USDT")}
        self.prices = {s: 100.0 for s in self.markets}
        self.free, self.locked = {"USDT": 1000.0}, {}
        self.orders, self.lists, self.calls = {}, {}, []
        self.fail_oco, self._id = 0, 0  # fail_oco: number of next OCO placements to refuse (-1 = all)

    def load_markets(self):
        return self.markets

    def market(self, s):
        return self.markets[s]

    def amount_to_precision(self, s, q):
        return f"{_math.floor(q / 0.01 + 1e-9) * 0.01:.2f}"

    def price_to_precision(self, s, p):
        return f"{round(p / 0.001) * 0.001:.3f}"

    def cost_to_precision(self, s, c):
        return f"{c:.2f}"

    def _oid(self):
        self._id += 1
        return str(self._id)

    def _sym(self, market_id):
        return next(s for s, m in self.markets.items() if m["id"] == market_id)

    def fetch_ticker(self, s):
        return {"last": self.prices[s]}

    def fetch_balance(self):
        assets = set(self.free) | set(self.locked)
        return {"free": dict(self.free),
                "total": {a: self.free.get(a, 0) + self.locked.get(a, 0) for a in assets}}

    def create_market_buy_order_with_cost(self, symbol, cost):
        px, base = self.prices[symbol], self.markets[symbol]["base"]
        self.free["USDT"] -= cost
        self.free[base] = self.free.get(base, 0) + cost / px * (1 - 0.001)  # fee taken in the coin
        self.calls.append(("buy", symbol, cost))
        return {"id": self._oid(), "average": px, "filled": cost / px, "cost": cost, "status": "closed"}

    def create_market_sell_order(self, symbol, amount):
        px, base = self.prices[symbol], self.markets[symbol]["base"]
        if amount <= 0 or amount > self.free.get(base, 0) + 1e-12:
            raise _ccxt.InsufficientFunds("Account has insufficient balance for requested action.")
        self.free[base] -= amount
        self.free["USDT"] += amount * px
        self.calls.append(("sell", symbol, amount))
        return {"id": self._oid(), "average": px, "filled": amount, "cost": amount * px, "status": "closed"}

    def privatePostOrderListOco(self, params):
        if self.fail_oco:
            self.fail_oco -= 1 if self.fail_oco > 0 else 0
            raise _ccxt.InvalidOrder("Order would trigger immediately.")
        sym = self._sym(params["symbol"])
        base, qty = self.markets[sym]["base"], float(params["quantity"])
        if qty > self.free.get(base, 0) + 1e-12:
            raise _ccxt.InsufficientFunds("Account has insufficient balance for requested action.")
        self.free[base] -= qty
        self.locked[base] = self.locked.get(base, 0) + qty
        lid = self._oid()
        sl = {"id": self._oid(), "symbol": sym, "status": "open", "amount": qty, "info": {"type": params["belowType"]}}
        tp = {"id": self._oid(), "symbol": sym, "status": "open", "amount": qty, "info": {"type": params["aboveType"]}}
        self.orders[sl["id"]], self.orders[tp["id"]] = sl, tp
        self.lists[lid] = {"status": "EXECUTING", "symbol": sym, "qty": qty, "legs": (sl["id"], tp["id"]),
                           "params": dict(params)}
        self.calls.append(("oco", sym, dict(params)))
        return {"orderListId": int(lid), "listOrderStatus": "EXECUTING",
                "orderReports": [{"orderId": int(sl["id"]), "type": params["belowType"]},
                                 {"orderId": int(tp["id"]), "type": params["aboveType"]}]}

    def privateGetOrderList(self, params):
        lst = self.lists.get(str(params["orderListId"]))
        if not lst:
            raise _ccxt.OrderNotFound("Order list does not exist.")
        return {"orderListId": int(params["orderListId"]), "listOrderStatus": lst["status"]}

    def privateDeleteOrderList(self, params):
        lid = str(params["orderListId"])
        lst = self.lists.get(lid)
        if not lst or lst["status"] != "EXECUTING":
            raise _ccxt.OrderNotFound("Unknown order sent.")
        lst["status"] = "ALL_DONE"
        for oid in lst["legs"]:
            self.orders[oid]["status"] = "canceled"
        base = self.markets[lst["symbol"]]["base"]
        self.locked[base] -= lst["qty"]
        self.free[base] = self.free.get(base, 0) + lst["qty"]
        self.calls.append(("cancel_oco", lid))
        return {"orderListId": int(lid), "listOrderStatus": "ALL_DONE"}

    def fetch_order(self, oid, symbol, params=None):
        if str(oid) not in self.orders:
            raise _ccxt.OrderNotFound(oid)
        return self.orders[str(oid)]

    def fetch_open_orders(self, symbol=None):
        return [o for o in self.orders.values() if o["status"] == "open"]

    def fire(self, list_id, leg, price):
        """Binance fills one leg of an OCO ('sl' or 'tp'): the coins are sold, the other leg expires."""
        lst = self.lists[str(list_id)]
        hit, other = lst["legs"] if leg == "sl" else lst["legs"][::-1]
        self.orders[hit].update(status="closed", filled=lst["qty"], average=price, cost=lst["qty"] * price)
        self.orders[other]["status"] = "expired"
        lst["status"] = "ALL_DONE"
        base = self.markets[lst["symbol"]]["base"]
        self.locked[base] -= lst["qty"]
        self.free["USDT"] += lst["qty"] * price

    def kinds(self, kind):
        return [c for c in self.calls if c[0] == kind]

    def open_lists(self):
        return [k for k, v in self.lists.items() if v["status"] == "EXECUTING"]


def spot_live_cfg(**kw):
    import dataclasses
    cfg = dataclasses.replace(Config(), market_type="spot", mode="testnet", fee_rate=0.001, spot_exchange_stops=True,
                              spot_stop_limit_slippage=0.005, binance_api_key="k", binance_api_secret="s")
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_live_spot_executor_oco_orders():
    from executor import BinanceExecutor
    fake = FakeBinanceSpot()
    ex = BinanceExecutor(spot_live_cfg(), exchange=fake)
    assert ex.exchange_stops
    assert not BinanceExecutor(spot_live_cfg(spot_exchange_stops=False), exchange=fake).exchange_stops
    sym = "ZEC/USDT"

    f = ex.open(sym, "long", 100.0, 100.0)                 # ~0.999 ZEC after the fee
    pos = {"symbol": sym, "side": "long", "entry_price": 100.0, "stop_loss": 98.0, "take_profit": 105.0, **f}
    ex.protect(pos)
    p = fake.kinds("oco")[-1][2]
    assert p["side"] == "SELL" and p["symbol"] == "ZECUSDT" and p["quantity"] == "0.99"
    assert p["belowType"] == "STOP_LOSS" and p["belowStopPrice"] == "98.000"   # market stop: always exits
    assert p["aboveType"] == "LIMIT_MAKER" and p["abovePrice"] == "105.000"
    assert pos["oco_id"] and pos["sl_order_id"] and pos["tp_order_id"] and fake.locked["ZEC"] == 0.99
    assert fake.orders[pos["sl_order_id"]]["info"]["type"] == "STOP_LOSS"

    # trail the stop: old OCO cancelled, new one with the new stop and the same target
    old = pos["oco_id"]
    ex.update_protection(pos, stop_loss=99.0)
    assert fake.lists[old]["status"] == "ALL_DONE" and fake.open_lists() == [pos["oco_id"]]
    assert fake.kinds("oco")[-1][2]["belowStopPrice"] == "99.000" and pos["stop_loss"] == 99.0

    # Binance refuses the new stop -> the old stop/target is put back and the error is raised
    fake.fail_oco = 1
    try:
        ex.update_protection(pos, stop_loss=99.5)
        raise AssertionError("refused stop accepted")
    except _ccxt.InvalidOrder:
        pass
    assert pos["stop_loss"] == 99.0 and fake.open_lists() == [pos["oco_id"]]
    assert fake.kinds("oco")[-1][2]["belowStopPrice"] == "99.000"

    # ...and if even that fails, the position is left without ids so the bot re-protects it later
    fake.fail_oco = 2
    try:
        ex.update_protection(pos, stop_loss=99.5)
        raise AssertionError("refused stop accepted")
    except RuntimeError as exc:
        assert "could not be restored" in str(exc)
    assert pos["oco_id"] is None and fake.open_lists() == [] and pos["stop_loss"] == 99.0
    assert ex.ensure_protection(pos) and fake.open_lists() == [pos["oco_id"]]

    # normal close: OCO cancelled first (it locks the coins), then a market sell
    fake.prices[sym] = 101.0
    c = ex.close(pos, 101.0)
    assert fake.open_lists() == [] and fake.kinds("sell")[-1][2] == 0.99 and abs(c["price"] - 101.0) < 1e-9
    assert not c.get("already_closed")

    # the OCO's stop already sold it -> no sell order, fill price taken from the stop leg
    f = ex.open(sym, "long", 100.0, 100.0)
    pos = {"symbol": sym, "side": "long", "entry_price": 100.0, "stop_loss": 98.0, "take_profit": 105.0, **f}
    ex.protect(pos)
    fake.fire(pos["oco_id"], "sl", 97.9)
    assert ex.closed_by_exchange(pos)
    n_sells = len(fake.kinds("sell"))
    c = ex.close(pos, 97.0)
    assert c["already_closed"] == "stop loss" and c["price"] == 97.9 and len(fake.kinds("sell")) == n_sells
    assert ex.ensure_protection(pos) == []                  # sold: nothing re-placed
    assert "ZEC/USDT" not in [p["symbol"] for p in ex.exchange_positions()]  # leftover dust is not a position

    # a pair without market stop orders gets a stop-limit a little below the stop
    fake2 = FakeBinanceSpot(order_types=("LIMIT", "LIMIT_MAKER", "MARKET", "STOP_LOSS_LIMIT"))
    ex2 = BinanceExecutor(spot_live_cfg(), exchange=fake2)
    f = ex2.open(sym, "long", 100.0, 100.0)
    pos = {"symbol": sym, "side": "long", "entry_price": 100.0, "stop_loss": 98.0, "take_profit": 105.0, **f}
    ex2.protect(pos)
    p = fake2.kinds("oco")[-1][2]
    assert p["belowType"] == "STOP_LOSS_LIMIT" and p["belowStopPrice"] == "98.000"
    assert p["belowPrice"] == "97.510" and p["belowTimeInForce"] == "GTC"


def _live_spot_bot(fake, tmp, state=None):
    import main as bot_main
    from executor import BinanceExecutor
    cfg = spot_live_cfg(llm_provider="gemini", gemini_api_key="unused", scan_all=False, symbol="ZEC/USDT",
                        state_file=os.path.join(tmp, "state.json"), decisions_file=os.path.join(tmp, "d.jsonl"))
    if state is not None:
        with open(cfg.state_file, "w") as f:
            json.dump(state, f)
    bot_main.make_executor = lambda c, st, dx: BinanceExecutor(c, exchange=fake)
    bot_main.build_market_report = lambda ex, c: {"symbol": c.symbol, "price": 100, "change_24h_pct": 0}
    bot_main.build_news_report = lambda c: {"headlines": []}
    return bot_main.Bot(cfg), bot_main


def test_live_spot_bot_oco_sync_and_failsafe():
    import tempfile
    fake = FakeBinanceSpot()
    bot, _ = _live_spot_bot(fake, tempfile.mkdtemp())
    sym = "ZEC/USDT"
    bot.client = FakeClient()

    bot.run_cycle()                                        # Judge BUYs (SL 98, TP 105) -> market buy + OCO
    pos = bot.position_for(sym)
    assert pos and pos["oco_id"] and fake.open_lists() == [pos["oco_id"]]

    fake.fire(pos["oco_id"], "tp", 105.0)                  # Binance's target fills while the bot is busy
    fake.prices[sym] = 104.0                               # (bot's own price check would not trigger)
    bot.check_exits()
    assert bot.positions == []
    tr = bot.state["trades"][-1]
    assert tr["exit_reason"] == "take profit hit" and tr["exit_price"] == 105.0 and tr["pnl"] > 0, tr

    # the bot's own check still works as a backup: price under the stop -> OCO cancelled, market sell
    fake.prices[sym] = 100.0
    bot.state.setdefault("debated", {}).clear()
    bot.run_cycle()
    pos = bot.position_for(sym)
    assert pos and pos["oco_id"]
    fake.prices[sym] = 97.5
    bot.check_exits()
    assert bot.positions == [] and fake.open_lists() == []
    assert bot.state["trades"][-1]["exit_reason"] == "stop loss hit" and fake.kinds("sell")

    # the OCO cannot be placed -> the position is sold at once, never left unprotected
    fake.prices[sym] = 100.0
    fake.fail_oco = -1
    bot.state["daily"]["realized_pnl"] = 0.0
    bot.state.get("cooldowns", {}).clear(); bot.state.setdefault("debated", {}).clear()
    n_sells = len(fake.kinds("sell"))
    bot.run_cycle()
    assert bot.positions == [] and bot.state["trades"][-1]["exit_reason"] == "emergency close"
    assert len(fake.kinds("sell")) == n_sells + 1          # coins sold straight away
    fake.fail_oco = 0


def test_live_spot_bot_startup_reconcile():
    import tempfile
    fake = FakeBinanceSpot()
    # ZEC: bought and protected, then the OCO stop sold it while the bot was down (dust left)
    fake.free["ZEC"] = 0.5
    fake.free["USDT"] -= 50
    res = fake.privatePostOrderListOco({"symbol": "ZECUSDT", "side": "SELL", "quantity": "0.50",
                                        "aboveType": "LIMIT_MAKER", "abovePrice": "105.000",
                                        "belowType": "STOP_LOSS", "belowStopPrice": "98.000"})
    zec_ids = {"oco_id": str(res["orderListId"]), "sl_order_id": str(res["orderReports"][0]["orderId"]),
               "tp_order_id": str(res["orderReports"][1]["orderId"])}
    fake.fire(zec_ids["oco_id"], "sl", 97.95)
    fake.free["ZEC"] = 0.0004
    # SOL: still held, but its OCO is gone (cancelled by hand) -> re-placed
    fake.free["SOL"] = 0.5
    base = {"side": "long", "entry_price": 100.0, "stop_loss": 98.0, "take_profit": 105.0, "cost": 50.0, "qty": 0.5,
            "market_type": "spot"}
    state = {"positions": [{**base, "symbol": "ZEC/USDT", **zec_ids},
                           {**base, "symbol": "SOL/USDT", "oco_id": "777", "sl_order_id": "778", "tp_order_id": "779"}],
             "trades": [], "recent_decisions": [], "paper_balance": 0,
             "daily": {"date": "2026-01-01", "realized_pnl": 0.0, "trades": 0, "start_equity": 1000}}
    bot, _ = _live_spot_bot(fake, tempfile.mkdtemp(), state)

    assert [p["symbol"] for p in bot.positions] == ["SOL/USDT"]
    zec = bot.state["trades"][-1]
    assert zec["symbol"] == "ZEC/USDT" and zec["exit_reason"] == "stop loss hit" and zec["exit_price"] == 97.95
    sol = bot.positions[0]
    assert sol["oco_id"] != "777" and fake.open_lists() == [sol["oco_id"]]
    assert bot.state["unmanaged_symbols"] == []            # ZEC dust is not flagged as someone else's position

    # a position that lost its OCO (e.g. a failed re-place) gets one again at the next exit check
    fake.privateDeleteOrderList({"symbol": "SOLUSDT", "orderListId": sol["oco_id"]})
    sol["oco_id"] = sol["sl_order_id"] = sol["tp_order_id"] = None
    bot.check_exits()
    assert sol["oco_id"] and fake.open_lists() == [sol["oco_id"]]


def test_notifier_never_leaks_token():
    import notify
    cfg = futures_cfg(telegram_bot_token="123:SECRET", telegram_chat_id="42")
    sent, logs = [], []

    def ok_post(url, json=None, timeout=None):
        sent.append((url, json))
        return types.SimpleNamespace(status_code=200)

    def bad_post(url, json=None, timeout=None):
        raise ConnectionError(f"failed to reach {url}")

    real = notify.requests.post
    try:
        notify.requests.post = ok_post
        n = notify.Notifier(cfg, log=logs.append)
        assert n.send("hello", wait=True) and sent[0][1] == {"chat_id": "42", "text": "[PAPER FUTURES] hello",
                                                              "disable_web_page_preview": True}
        assert n.send("x", key="k", every_seconds=60, wait=True) and not n.send("y", key="k", every_seconds=60)
        notify.requests.post = bad_post
        n.send("boom", wait=True)
        assert logs and all("SECRET" not in line for line in logs), logs
        assert not notify.Notifier(futures_cfg(telegram_bot_token="", telegram_chat_id="")).send("off")
    finally:
        notify.requests.post = real


# ---------------------------------------------------------------- dynamic leverage, sizing, quality
def dyn_cfg(**kw):
    return futures_cfg(min_leverage=10, max_leverage=50, leverage=20, risk_based_sizing=True,
                       risk_per_trade_pct=0.01, max_risk_per_trade_pct=0.015, max_total_risk_pct=0.06,
                       max_position_pct=0.10, max_total_exposure_pct=0.50, max_open_positions=5, **kw)


def test_dynamic_leverage_and_risk_sizing():
    rm = RiskManager(dyn_cfg())
    st, sym, eq = fresh_state(), "SOL/USDT:USDT", 600.0
    short = {"action": "SHORT", "confidence": 0.8, "stop_loss": 100.5, "take_profit": 98.0, "leverage": 50}

    a, note = rm.check(short, 100, st, eq, symbol=sym)    # 0.5% stop: 50x is safe (liq ~1.5%)
    assert a["leverage"] == 50 and abs(a["risk_pct"] - 0.01) < 1e-12, note
    notional = eq * 0.01 / (0.005 + 0.001)                 # risk / (stop + round-trip fees)
    assert abs(a["size_pct"] - notional / 50 / eq) < 1e-12

    wide = {**short, "stop_loss": 102.0, "take_profit": 95.0}   # 2% stop: 50x would liquidate first
    a, note = rm.check(wide, 100, st, eq, symbol=sym)
    assert a["leverage"] == 21 and "lowered" in note, note
    assert 2 * 0.02 < rm.cfg.liquidation_distance_at(a["leverage"]) + 1e-9

    a, _ = rm.check({**short, "leverage": 5}, 100, st, eq, symbol=sym)    # below MIN -> MIN
    assert a["leverage"] == 10
    a, _ = rm.check({**short, "leverage": 99}, 100, st, eq, symbol=sym)   # above MAX -> MAX
    assert a["leverage"] == 50
    a, _ = rm.check({**short, "risk_pct": 0.05}, 100, st, eq, symbol=sym)  # risk capped at the max
    assert abs(a["risk_pct"] - 0.015) < 1e-12
    a, _ = rm.check({**short, "risk_pct": 1.2}, 100, st, eq, symbol=sym)   # "1.2" = percent
    assert abs(a["risk_pct"] - 0.012) < 1e-12

    # margin cap binds (low leverage, tight stop): smaller position and a smaller real risk
    tight = {**short, "stop_loss": 100.3, "take_profit": 99.0, "leverage": 10, "risk_pct": 0.015}
    a, note = rm.check(tight, 100, st, eq, symbol=sym)
    assert abs(a["size_pct"] - 0.10) < 1e-12 and a["risk_pct"] < 0.015 and "margin limits" in note, note

    # total open risk: existing stops already risk 5.6% of equity -> only 0.4% left
    st2 = fresh_state()
    st2["positions"] = [{"symbol": "X/USDT:USDT", "side": "long", "entry_price": 10.0, "stop_loss": 9.0,
                         "qty": 600 * 0.056 / 1.0, "cost": 30}]
    a, note = rm.check(short, 100, st2, eq, symbol=sym)
    assert a["risk_pct"] < 0.0045 and "total open risk" in note, note
    st2["positions"][0]["qty"] = 600 * 0.059 / 1.0
    assert rm.check(short, 100, st2, eq, symbol=sym)[0]["action"] == "HOLD"


def test_trade_quality_filters():
    from risk import open_risk_pct
    rm = RiskManager(dyn_cfg())
    st, sym = fresh_state(), "SOL/USDT:USDT"
    long = {"action": "BUY", "confidence": 0.8, "stop_loss": 99.0, "take_profit": 103.0, "leverage": 20}
    good = {"technical": {"bias": "bullish", "score": 0.5}, "news": {"score": 0.1},
            "bull": {"conviction": 0.7}, "bear": {"conviction": 0.4}}
    assert rm.check(long, 100, st, 600, symbol=sym, council=good)[0]["action"] == "BUY"
    for change, why in (({"technical": {"bias": "bearish", "score": -0.4}}, "technical"),
                        ({"technical": {"error": "x"}}, "missing"),
                        ({"news": {"score": -0.7}}, "news"),
                        ({"bear": {"conviction": 0.8}}, "bear case stronger")):
        a, note = rm.check(long, 100, st, 600, symbol=sym, council={**good, **change})
        assert a["action"] == "HOLD" and why in note, (change, note)

    # fees count in reward:risk: 1.5R before fees is not 1.5R after them
    a, note = rm.check({**long, "stop_loss": 99.6, "take_profit": 100.6}, 100, st, 600, symbol=sym, council=good)
    assert a["action"] == "HOLD" and "after fees" in note, note

    # cooldown after a loss on the pair
    st["cooldowns"] = {sym: "2999-01-01T00:00:00+00:00"}
    a, note = rm.check(long, 100, st, 600, symbol=sym, council=good)
    assert a["action"] == "HOLD" and "cooling down" in note

    assert abs(open_risk_pct([{"side": "short", "entry_price": 100, "stop_loss": 102, "qty": 3}], 600) - 0.01) < 1e-12
    assert open_risk_pct([{"side": "long", "entry_price": 100, "stop_loss": 101, "qty": 3}], 600) == 0  # stop in profit


def test_quick_scans_and_paper_leverage():
    import tempfile

    import main as bot_main
    from executor import PaperFuturesExecutor
    ex = PaperFuturesExecutor(dyn_cfg(), fresh_state(), None)
    f = ex.open("SOL/USDT:USDT", "long", 20.0, 100.0, leverage=40)
    assert f["leverage"] == 40 and abs(f["notional"] - 800) < 1e-9
    assert abs(f["liquidation_price"] - 100 * (1 - 1 / 40 + 0.005)) < 1e-9

    tmp = tempfile.mkdtemp()
    cfg = dyn_cfg(mode="paper", llm_provider="gemini", gemini_api_key="unused", scan_all=True,
                  state_file=os.path.join(tmp, "s.json"), decisions_file=os.path.join(tmp, "d.jsonl"),
                  council_candidates=4, scan_candidates=1, scan_min_score=2.0, redebate_minutes=120,
                  redebate_score_jump=1.5, cooldown_hours=6)
    import executor as executor_mod
    bot_main.make_executor = executor_mod.make_executor   # undo the fake-exchange patch of earlier tests
    bot = bot_main.Bot(cfg)
    bot.executor.ex = None
    bot.client = FakeClient()
    prices = {"A/USDT:USDT": 100.0, "B/USDT:USDT": 100.0, "C/USDT:USDT": 100.0}
    bot.executor.price = lambda symbol=None: prices[symbol]
    bot_main.build_market_report = lambda ex, c: {"symbol": c.symbol, "price": 100, "change_24h_pct": 0}
    bot_main.build_news_report = lambda c: {"headlines": []}
    rows = [{"symbol": s, "direction": "long", "score": sc, "reasons": [], "change_24h_pct": 0}
            for s, sc in (("A/USDT:USDT", 6.0), ("B/USDT:USDT", 5.0), ("C/USDT:USDT", 4.0))]
    bot_main.scan = lambda ex, c, log=None: [dict(r) for r in rows]

    bot.run_cycle(review=False)                       # quick scan: only the best NEW pair, no reviews
    assert [p["symbol"] for p in bot.positions] == ["A/USDT:USDT"] and len(bot.client.calls) == 5
    bot.client.calls.clear()
    bot.run_cycle(review=False)                       # A is held -> B is next
    assert [p["symbol"] for p in bot.positions] == ["A/USDT:USDT", "B/USDT:USDT"]
    assert len(bot.client.calls) == 5                 # held pairs are NOT reviewed in quick scans
    bot.client.calls.clear()
    bot.run_cycle(review=True)                        # full cycle: reviews A and B, then debates C
    assert len(bot.client.calls) == 15 and len(bot.positions) == 3
    for p in bot.positions:
        assert p["leverage"] and p["risk_pct"]

    # while entries are blocked (daily loss limit) no new pairs are debated, only held ones reviewed
    real_scan = bot_main.scan
    bot_main.scan = lambda ex, c, log=None: (_ for _ in ()).throw(AssertionError("should not scan"))
    bot.state["daily"].update(realized_pnl=-1000.0, start_equity=600.0)
    bot.client.calls.clear()
    bot.run_cycle(review=True)
    assert len(bot.client.calls) == 15                # 3 reviews, no new pair
    bot.client.calls.clear()
    bot.run_cycle(review=False)
    assert bot.client.calls == []
    bot.state["daily"].update(realized_pnl=0.0)
    bot_main.scan = real_scan

    # a pair debated recently is skipped by quick scans unless its setup changed a lot
    bot.positions.clear()
    bot.client.calls.clear()
    rows[:] = [{"symbol": "A/USDT:USDT", "direction": "long", "score": 6.5, "reasons": [], "change_24h_pct": 0}]
    bot.run_cycle(review=False)
    assert bot.client.calls == []                     # +0.5 is not a big enough change
    rows[0]["score"] = 8.0
    bot.run_cycle(review=False)
    assert len(bot.client.calls) == 5                 # +2.0 is


def test_social_sentiment():
    import social
    h = [{"relevance": "asset", "hours_ago": x} for x in (1, 2, 3, 20, 40)] + [{"relevance": "macro", "hours_ago": 1}]
    v = social.headline_velocity(h)
    assert v == {"asset_headlines_48h": 5, "asset_headlines_6h": 3, "headline_trend": "accelerating"}
    assert social._clean_base("1000PEPE") == "PEPE" and social._clean_base("SOL") == "SOL"
    assert social.grok_x_sentiment(futures_cfg(xai_api_key=""), "SOL") == {}

    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, body=json, headers=headers)
        out = {"output": [{"type": "custom_tool_call", "name": "x_search"},
                          {"type": "message", "content": [{"type": "output_text", "text":
                           '```json\n{"mention_trend": "spiking", "sentiment": 0.6, "driver": "hype", '
                           '"hype_or_bot_risk": "high", "narratives": ["airdrop"], "summary": "x"}\n```'}]}],
               "usage": {"server_side_tool_usage_details": {"x_posts_fetched": 19}}}
        return types.SimpleNamespace(status_code=200, json=lambda: out)

    social._CACHE.clear()
    cfg = futures_cfg(xai_api_key="xai-test", xai_model="grok-4.7", xai_max_turns=2, social_cache_minutes=30)
    r = social.grok_x_sentiment(cfg, "1000PEPE", "Pepe", post=fake_post)
    assert r["driver"] == "hype" and r["x_posts_fetched"] == 19 and "Grok" in r["source"]
    assert seen["url"].endswith("/v1/responses") and seen["body"]["tools"][0]["type"] == "x_search"
    assert seen["body"]["max_turns"] == 2 and "$PEPE" in seen["body"]["input"][1]["content"]
    assert "xai-test" not in str(seen["body"])          # the key travels only in the header
    calls = []
    social.grok_x_sentiment(cfg, "PEPE", post=lambda *a, **k: calls.append(1))   # cached: no second call
    assert calls == []

    social._CACHE.clear()
    boom = social.grok_x_sentiment(cfg, "SOL", post=lambda *a, **k: (_ for _ in ()).throw(TimeoutError("t")))
    assert boom == {"error": "Grok unavailable (TimeoutError)"}


def test_network_failure_is_short_and_retried():
    import tempfile

    import ccxt
    import main as bot_main
    import executor as executor_mod
    bot_main.make_executor = executor_mod.make_executor
    tmp = tempfile.mkdtemp()
    cfg = dyn_cfg(mode="paper", llm_provider="gemini", gemini_api_key="unused", scan_all=False, symbol="ZEC/USDT",
                  state_file=os.path.join(tmp, "s.json"), decisions_file=os.path.join(tmp, "d.jsonl"))
    bot = bot_main.Bot(cfg)
    bot.executor.ex = None
    bot.executor.price = lambda symbol=None: 100.0
    lines = []
    real_log = bot_main.log
    bot_main.log = lines.append
    try:
        def offline(*a, **k):
            raise ccxt.NetworkError("binanceusdm GET https://fapi.binance.com failed to resolve")
        bot_main.build_market_report = offline
        bot.run_cycle()
    finally:
        bot_main.log = real_log
    assert bot.network_failed is True
    assert any(l.startswith("NETWORK:") and "retrying in" in l for l in lines), lines
    assert not any("Traceback" in l for l in lines)


# ---------------------------------------------------------------- noise, direction, chasing, scale-in, second look
def master_cfg(**kw):
    base = dict(min_stop_atr=1.5, max_same_direction=2, max_new_per_cycle=2, chase_max_24h_pct=8.0, chase_rsi=40.0,
                max_adds=1, add_max_toward_stop=0.6, judge_second_look=True)
    base.update(kw)
    return dyn_cfg(**base)


def test_noise_direction_and_chasing_rules():
    rm = RiskManager(master_cfg())
    st, sym = fresh_state(), "SOL/USDT:USDT"
    short = {"action": "SHORT", "confidence": 0.8, "stop_loss": 102.0, "take_profit": 95.0, "leverage": 20}
    calm = {"change_24h_pct": -2.0, "indicators": {"1h": {"atr_pct": 1.0, "rsi14": 45}}}
    assert rm.check(short, 100, st, 600, symbol=sym, market=calm)[0]["action"] == "SHORT"       # 2% stop = 2 ATR
    noisy = {"change_24h_pct": -2.0, "indicators": {"1h": {"atr_pct": 1.6, "rsi14": 45}}}
    a, note = rm.check(short, 100, st, 600, symbol=sym, market=noisy)                           # needs 2.4%
    assert a["action"] == "HOLD" and "noise" in note, note
    chase = {"change_24h_pct": -10.0, "indicators": {"1h": {"atr_pct": 1.0, "rsi14": 38}}}
    a, note = rm.check(short, 100, st, 600, symbol=sym, market=chase)
    assert a["action"] == "HOLD" and "chasing" in note, note
    long_chase = {"change_24h_pct": 12.0, "indicators": {"1h": {"atr_pct": 1.0, "rsi14": 71}}}
    long = {"action": "BUY", "confidence": 0.8, "stop_loss": 98.0, "take_profit": 105.0, "leverage": 20}
    assert "chasing" in rm.check(long, 100, st, 600, symbol=sym, market=long_chase)[1]
    st["positions"] = [{"symbol": f"X{i}/USDT:USDT", "side": "short", "cost": 5, "entry_price": 1, "stop_loss": 1.01, "qty": 1}
                       for i in range(2)]
    a, note = rm.check(short, 100, st, 600, symbol=sym, market=calm)
    assert a["action"] == "HOLD" and "2 shorts" in note, note
    assert rm.check(long, 100, st, 600, symbol=sym, market=calm)[0]["action"] == "BUY"           # other side is fine


def test_scale_in_rules_and_execution():
    from executor import PaperFuturesExecutor
    cfg = master_cfg()
    rm = RiskManager(cfg)
    ex = PaperFuturesExecutor(cfg, fresh_state(), None)
    sym = "SOL/USDT:USDT"
    f = ex.open(sym, "short", 15.0, 100.0, leverage=20)                    # 300 notional, 3 units
    pos = {"symbol": sym, "side": "short", "entry_price": 100.0, "stop_loss": 102.0, "take_profit": 92.0, **f}
    st = fresh_state(); st["positions"] = [pos]
    add = {"action": "ADD", "confidence": 0.75, "stop_loss": 102.0}

    assert "under water" in rm.check(add, 99.0, st, 600, symbol=sym)[1]       # winning: no add
    assert "too late" in rm.check(add, 101.5, st, 600, symbol=sym)[1]         # 75% of the way to the stop
    assert "may not move" in rm.check({**add, "stop_loss": 103.0}, 100.8, st, 600, symbol=sym)[1]
    a, note = rm.check(add, 100.8, st, 600, symbol=sym)
    assert a["action"] == "ADD" and a["stop_loss"] == 102.0, note
    # the WHOLE position at the unchanged stop risks no more than one trade's budget (1.5% of 600 = 9)
    new_qty, new_entry = 3 + a["qty"], a["new_entry"]
    loss_at_stop = (102.0 - new_entry) * new_qty + 2 * cfg.trade_fee_rate * new_entry * new_qty
    assert loss_at_stop <= 0.015 * 600 + 1e-6 and 100.0 < new_entry < 100.8, (loss_at_stop, new_entry)

    fill = ex.add(pos, a["qty"], 100.8)
    assert abs(fill["margin"] - a["qty"] * 100.8 / 20) < 1e-9
    pos["adds"] = 1
    assert "already added" in rm.check(add, 100.8, st, 600, symbol=sym)[1]    # only once


def test_bot_scale_in_and_cycle_limit():
    import tempfile

    import executor as executor_mod
    import main as bot_main
    bot_main.make_executor = executor_mod.make_executor
    tmp = tempfile.mkdtemp()
    cfg = master_cfg(mode="paper", llm_provider="gemini", gemini_api_key="unused", scan_all=True, judge_second_look=False,
                     state_file=os.path.join(tmp, "s.json"), decisions_file=os.path.join(tmp, "d.jsonl"),
                     council_candidates=4, scan_min_score=2.0, max_same_direction=5, max_new_per_cycle=2)
    bot = bot_main.Bot(cfg)
    bot.executor.ex = None
    bot.client = FakeClient()
    prices = {s: 100.0 for s in ("A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT")}
    bot.executor.price = lambda symbol=None: prices[symbol]
    bot_main.build_market_report = lambda ex, c: {"symbol": c.symbol, "price": 100, "change_24h_pct": 0}
    bot_main.build_news_report = lambda c: {"headlines": []}
    bot_main.scan = lambda ex, c, log=None: [{"symbol": s, "direction": "long", "score": 6 - i, "reasons": [], "change_24h_pct": 0}
                                               for i, s in enumerate(prices)]
    bot.run_cycle()
    assert len(bot.positions) == 2                                         # max 2 new per cycle, C refused
    assert "this cycle" in bot.state["recent_decisions"][-1]["note"]

    class Adder(FakeClient):
        def create(self, model, max_tokens, system, messages):
            self.calls.append(model)
            body = ({"action": "ADD", "confidence": 0.8, "stop_loss": 98.0, "reasoning": "retest of support"}
                    if "JUDGE" in system else {"bias": "bullish", "score": 0.5, "summary": "ok", "thesis": "x", "conviction": 0.6})
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(body))])
    bot.client = Adder()
    pos = bot.position_for("A/USDT:USDT")
    prices["A/USDT:USDT"] = 99.2                                           # under water, 40% of the way to the stop
    bot.meet(bot.for_symbol("A/USDT:USDT"))
    assert pos["adds"] == 1 and pos["stop_loss"] == 98.0 and 99.2 < pos["entry_price"] < 100.0, pos
    assert pos["adds_log"][0]["reason"] == "retest of support"
    import dashboard
    acts = [o["action"] for o in dashboard.build_payload(cfg)["orders"]]
    assert "add to long" in acts, acts


def test_judge_second_look():
    from agents import run_council
    cfg = master_cfg(judge_second_look=True)
    cfg.analyst_model, cfg.judge_model = "a", "j"

    class Council(FakeClient):
        def __init__(self, confirm):
            super().__init__(); self.confirm = confirm
        def create(self, model, max_tokens, system, messages):
            self.calls.append("review" if "SECOND, INDEPENDENT LOOK" in system else model)
            if "SECOND, INDEPENDENT LOOK" in system:
                body = {"confirm": self.confirm, "action": "BUY" if self.confirm else "HOLD", "stop_loss": 97.5,
                        "risk_pct": 0.006, "pre_mortem": "a market-wide bounce", "checklist": {"location": "pass"},
                        "reasoning": "all checks pass" if self.confirm else "stop inside noise"}
            elif "JUDGE" in system:
                body = {"action": "BUY", "confidence": 0.8, "stop_loss": 98, "take_profit": 105, "risk_pct": 0.01, "reasoning": "go"}
            else:
                body = {"bias": "bullish", "score": 0.5, "summary": "x", "thesis": "x", "conviction": 0.6}
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(body))])

    market = {"symbol": "A/USDT", "price": 100, "change_24h_pct": 0}
    c = Council(True)
    out = run_council(c, cfg, market, {}, {"position": None})
    assert c.calls.count("review") == 1 and out["judge"]["action"] == "BUY"
    assert out["judge"]["stop_loss"] == 97.5 and out["judge"]["risk_pct"] == 0.006     # improved by the review
    assert out["judge"]["second_look"]["pre_mortem"] == "a market-wide bounce"
    c = Council(False)
    out = run_council(c, cfg, market, {}, {"position": None})
    assert out["judge"]["action"] == "HOLD" and out["judge"]["proposed_action"] == "BUY"
    assert "stop inside noise" in out["judge"]["reasoning"]

    class Holder(Council):
        def create(self, model, max_tokens, system, messages):
            if "JUDGE" in system and "SECOND" not in system:
                self.calls.append(model)
                return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text='{"action": "HOLD", "confidence": 0.4}')])
            return super().create(model, max_tokens, system, messages)
    c = Holder(True)
    run_council(c, cfg, market, {}, {"position": None})
    assert "review" not in c.calls                                          # no extra call when not trading


def test_live_add_resizes_exchange_orders():
    from executor import BinanceFuturesExecutor
    fake = FakeBinanceFutures()
    ex = BinanceFuturesExecutor(futures_cfg(mode="testnet", leverage=20, max_leverage=20), exchange=fake)
    sym = "ZEC/USDT:USDT"
    f = ex.open(sym, "short", 30.0, 100.0, leverage=20)
    pos = {"symbol": sym, "side": "short", "entry_price": 100.0, "stop_loss": 103.0, "take_profit": 92.0, **f}
    ex.protect(pos)
    old = (pos["sl_order_id"], pos["tp_order_id"])
    fake.prices[sym] = 101.0
    fill = ex.add(pos, 2.0, 101.0)
    assert fake.positions[sym]["side"] == "short" and fill["qty"] == 2.0
    pos["qty"] += fill["qty"]
    ex.resize_protection(pos)
    assert all(fake.orders[o]["status"] == "canceled" for o in old)
    trig = fake.kinds("trigger")[-2:]
    assert all(t[3] == pos["qty"] for t in trig) and trig[0][4]["stopLossPrice"] == 103.0


def test_full_direction_is_not_debated():
    import tempfile

    import executor as executor_mod
    import main as bot_main
    bot_main.make_executor = executor_mod.make_executor
    tmp = tempfile.mkdtemp()
    cfg = master_cfg(mode="paper", llm_provider="gemini", gemini_api_key="unused", scan_all=True, judge_second_look=False,
                     state_file=os.path.join(tmp, "s.json"), decisions_file=os.path.join(tmp, "d.jsonl"),
                     council_candidates=4, scan_min_score=2.0, max_same_direction=2)
    bot = bot_main.Bot(cfg)
    bot.positions.extend({"symbol": f"H{i}/USDT:USDT", "side": "short", "qty": 1, "entry_price": 1, "stop_loss": 1.02,
                          "take_profit": 0.95, "cost": 5, "margin": 5} for i in range(2))
    bot_main.scan = lambda ex, c, log=None: [
        {"symbol": "S/USDT:USDT", "direction": "short", "score": 7, "reasons": []},
        {"symbol": "L/USDT:USDT", "direction": "long", "score": 5, "reasons": []}]
    targets, _ = bot.pick_targets(review=False)
    assert [t[0] for t in targets] == ["L/USDT:USDT"], targets


def test_backup_providers_when_gemini_quota_runs_out():
    import llm
    from agents import Judge

    class Resp:
        def __init__(self, code, body):
            self.status_code, self._body, self.text = code, body, json.dumps(body)
        def json(self):
            return self._body

    quota = Resp(429, {"error": {"message": "You exceeded your current quota"}})
    llm.reset_resting()
    real_post, real_sleep = llm.requests.post, llm.time.sleep
    llm.requests.post, llm.time.sleep = (lambda *a, **k: quota), (lambda s: None)   # every Gemini model: quota
    seen = []

    def grok_post(url, json=None, headers=None, timeout=None):
        seen.append(("grok", url, json, headers)); return Resp(429, {"error": {"message": "credits exhausted"}})

    def groq_post(url, json=None, headers=None, timeout=None):
        seen.append(("groq", url, json, headers))
        if "response_format" in json:                       # this model has no JSON mode
            return Resp(400, {"error": {"message": "response_format is not supported"}})
        return Resp(200, {"choices": [{"message": {"content": '{"action": "HOLD", "confidence": 0.5, "reasoning": "ok"}'}}]})
    try:
        cfg = futures_cfg(llm_provider="gemini", gemini_api_key="g", xai_api_key="xai-secret", groq_api_key="gsk-secret",
                          backup_providers=("grok", "groq"), xai_chat_model="grok-4.7", groq_model="openai/gpt-oss-120b",
                          fallback_models=("gemini-3.5-flash",))
        client = llm.make_client(cfg)
        assert isinstance(client, llm.ChainClient) and [b.name for b in client.backups] == ["grok", "groq"]
        client.backups[0]._post, client.backups[1]._post = grok_post, groq_post
        out = Judge(client, "gemini-flash-latest", True).run({"market": {}})
        assert out["action"] == "HOLD" and out["_model"] == "groq:openai/gpt-oss-120b", out
        g = [x for x in seen if x[0] == "grok"][0]
        assert g[1] == "https://api.x.ai/v1/chat/completions" and g[2]["model"] == "grok-4.7"
        assert g[3]["Authorization"] == "Bearer xai-secret" and "xai-secret" not in g[1]
        assert g[2]["messages"][0]["role"] == "system" and "JUDGE" in g[2]["messages"][0]["content"]
        q = [x for x in seen if x[0] == "groq"]
        assert q[0][1] == "https://api.groq.com/openai/v1/chat/completions" and len(q) == 2   # retried without JSON mode

        # every provider failing -> the agent reports an error (a failed Judge becomes HOLD upstream)
        client.backups[1]._post = lambda *a, **k: Resp(503, {"error": {"message": "down"}})
        bad = Judge(client, "gemini-flash-latest", True).run({"market": {}})
        assert "error" in bad and "every AI provider failed" in bad["error"]
        assert "xai-secret" not in bad["error"] and "gsk-secret" not in bad["error"]

        # no backup keys -> Gemini alone (still wrapped, so quota rests work the same way)
        plain = llm.make_client(futures_cfg(llm_provider="gemini", gemini_api_key="g", xai_api_key="", groq_api_key="",
                                            cerebras_api_key="", mistral_api_key="", github_models_token="",
                                            openrouter_api_key=""))
        assert isinstance(plain, llm.ChainClient) and plain.backups == []
    finally:
        llm.requests.post, llm.time.sleep = real_post, real_sleep
        llm.reset_resting()


def test_groq_rate_limits_wait_then_switch_model():
    import llm

    class Resp:
        def __init__(self, code, text, headers=None):
            self.status_code, self.text, self.headers = code, text, headers or {}
        def json(self):
            return json.loads(self.text)

    ok = Resp(200, json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]}))
    limited = lambda s: Resp(429, json.dumps({"error": {"message": f"Rate limit reached on tokens per minute (TPM). Please try again in {s}"}}))
    calls, slept = [], []

    def post(url, json=None, headers=None, timeout=None):
        calls.append(json["model"])
        return queue.pop(0)

    c = llm.OpenAICompatClient("groq", "https://api.groq.com/openai/v1", "k", "big,small", post=post, sleep=slept.append)
    queue = [limited("6.5s"), ok]                       # short wait -> wait it out, same model
    assert c.create(None, 50, "s", [{"role": "user", "content": "x"}]).model == "groq:big"
    assert calls == ["big", "big"] and slept == [7.0]
    calls.clear(); slept.clear()
    queue = [limited("2m10s"), ok]                      # long wait -> switch to the next model at once
    assert c.create(None, 50, "s", [{"role": "user", "content": "x"}]).model == "groq:small"
    assert calls == ["big", "small"] and slept == []
    calls.clear(); slept.clear()
    queue = [limited("45s"), limited("30s"), ok]        # every model busy -> wait for the soonest, then retry it
    assert c.create(None, 50, "s", [{"role": "user", "content": "x"}]).model == "groq:small"
    assert calls == ["big", "small", "small"] and slept == [30.5]


def test_free_backup_providers_are_wired():
    import llm
    keys = dict(xai_api_key="", groq_api_key="", cerebras_api_key="c-key", mistral_api_key="m-key",
                github_models_token="gh-key", openrouter_api_key="or-key")
    cfg = futures_cfg(llm_provider="gemini", gemini_api_key="g", **keys,
                      backup_providers=("grok", "groq", "cerebras", "mistral", "github", "openrouter"))
    got = {b.name: b for b in llm.backup_clients(cfg)}
    assert list(got) == ["cerebras", "mistral", "github", "openrouter"], list(got)   # no key -> skipped
    assert got["cerebras"].base_url == "https://api.cerebras.ai/v1"
    assert got["mistral"].base_url == "https://api.mistral.ai/v1"
    assert got["github"].base_url == "https://models.github.ai/inference"
    assert got["openrouter"].base_url == "https://openrouter.ai/api/v1"
    assert all(m.endswith(":free") for m in got["openrouter"].models)               # never a paid model by default
    assert got["cerebras"].api_key == "c-key" and got["github"].api_key == "gh-key"


def test_providers_rest_after_failure_then_meeting_is_skipped():
    import llm
    llm.reset_resting()
    now = [1000.0]

    class Prov:
        def __init__(self, name=None, fail=False, retry_after=None):
            if name:
                self.name = name
            self.label, self.fail, self.retry_after, self.calls = name or "g", fail, retry_after, 0

        def create(self, **kw):
            self.calls += 1
            if self.fail:
                exc = RuntimeError(f"{self.label} quota")
                exc.retry_after = self.retry_after
                raise exc
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="{}")], model=self.label)

    gem, groq, cer = Prov(fail=True), Prov("groq", fail=True, retry_after=600), Prov("cerebras")
    chain = llm.ChainClient(gem, [groq, cer], rest_seconds=180, clock=lambda: now[0])
    ask = lambda: chain.create(model="m", max_tokens=10, system="s", messages=[])
    assert ask().model == "cerebras" and (gem.calls, groq.calls, cer.calls) == (1, 1, 1)
    assert ask().model == "cerebras" and (gem.calls, groq.calls, cer.calls) == (1, 1, 2)   # resting ones skipped
    cer.fail = True
    try:
        ask()
        assert False
    except RuntimeError as exc:
        assert "every AI provider failed" in str(exc)
    assert not chain.available() and chain.resting_until() == 1180.0
    calls = (gem.calls, groq.calls, cer.calls)
    try:
        ask()
        assert False
    except llm.AllResting:
        pass
    assert (gem.calls, groq.calls, cer.calls) == calls                                     # nothing was sent
    now[0] += 181                                    # Gemini and Cerebras wake up; Groq asked for 600 s
    gem.fail = cer.fail = False
    assert chain.available() and ask().model == "g" and groq.calls == 1

    # the same backup rests for the Judge's chain too (one key, one quota)
    other = llm.ChainClient(Prov(fail=True), [groq], clock=lambda: now[0])
    assert other.available()                         # its own primary has not failed yet
    try:
        other.create(model="m", max_tokens=10, system="s", messages=[])
    except RuntimeError:
        pass
    assert groq.calls == 1 and not other.available()

    # a bot whose AI is all resting skips the meeting: no data fetched, nothing recorded
    import tempfile
    import main as bot_main
    tmp = tempfile.mkdtemp()
    cfg = Config()  # offline: no real AI key or state files needed (the client is replaced below)
    cfg.mode, cfg.llm_provider, cfg.gemini_api_key = "paper", "gemini", "unused-test-key"
    cfg.state_file, cfg.decisions_file = os.path.join(tmp, "state.json"), os.path.join(tmp, "d.jsonl")
    bot = bot_main.Bot(cfg)
    bot.executor.ex = None
    bot.client = other
    fetched = []
    real_report = bot_main.build_market_report
    bot_main.build_market_report = lambda ex, c: fetched.append(c.symbol) or {}
    try:
        before = len(bot.state["recent_decisions"])
        assert bot.meet(bot.for_symbol("BTC/USDT")) == "SKIPPED"
        assert fetched == [] and len(bot.state["recent_decisions"]) == before
    finally:
        bot_main.build_market_report = real_report
        llm.reset_resting()


def test_analyst_reports_are_reused_while_still_valid():
    from dataclasses import replace
    cfg = replace(Config(), news_reuse_minutes=60, tech_reuse_minutes=60, tech_reuse_max_move_pct=0.5,
                  judge_second_look=False)

    class Counting(FakeClient):
        def create(self, model, max_tokens, system, messages):
            first = system.splitlines()[0]          # "You are the TECHNICAL ANALYST ..." etc.
            who = next(k for k in ("TECHNICAL", "NEWS", "BULL", "BEAR", "JUDGE") if k in first)
            self.calls.append(who)
            body = {"bias": "neutral", "score": 0, "summary": "x", "sentiment": "neutral", "thesis": "x",
                    "conviction": 0.4, "action": "HOLD", "confidence": 0.3, "reasoning": "wait"}
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(body))])

    def market(price, candle):
        return {"symbol": "A/USDT", "price": price, "change_24h_pct": 0,
                "last_12_candles_1h": [{"t": "09:00", "c": 1}, {"t": candle, "c": price}]}

    memo, c = {}, Counting()

    def meet(m):
        c.calls.clear()
        return run_council(c, cfg, m, {}, {}, memo=memo)

    meet(market(100, "10:00"))
    assert sorted(c.calls) == ["BEAR", "BULL", "JUDGE", "NEWS", "TECHNICAL"], c.calls
    out = meet(market(100.2, "10:00"))                         # same candle, +0.2%: both analysts reused
    assert "TECHNICAL" not in c.calls and "NEWS" not in c.calls and len(c.calls) == 3, c.calls
    assert out["technical"]["_reused"] and out["news"]["_reused"]
    meet(market(101, "10:00"))                                 # +1%: price moved, chart read again
    assert "TECHNICAL" in c.calls and "NEWS" not in c.calls
    meet(market(101, "11:00"))                                 # a new candle closed: chart read again
    assert "TECHNICAL" in c.calls and "NEWS" not in c.calls
    memo[("news", "A/USDT")]["at"] -= 61 * 60                  # an hour later the news is read again
    meet(market(101, "11:00"))
    assert "NEWS" in c.calls

    class Broken(FakeClient):
        def create(self, **kw):
            raise RuntimeError("quota")
    memo.clear()
    run_council(Broken(), cfg, market(100, "12:00"), {}, {}, memo=memo)
    assert memo == {}                                          # failed reports are never reused


def _synthetic_candles(days=110, drift=0.0004, seed=7):
    """Hourly candles with a steady trend plus swings (so stops AND targets get hit), and daily candles."""
    rng = np.random.default_rng(seed)
    n = days * 24
    t = np.arange(n)
    close = 100 * np.exp(drift * t) * (1 + 0.025 * np.sin(t / 18)) * (1 + rng.normal(0, 0.002, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    ltf = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                        "volume": rng.uniform(900, 1100, n)}, index=idx)
    htf = ltf.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return ltf, htf


def test_backtest_exit_rules():
    from backtest import exit_fill
    # long, stop 98, target 105
    assert exit_fill("long", 100, 101, 99, 98, 105) == (None, None)
    assert exit_fill("long", 100, 106, 99, 98, 105) == (105, "take profit hit")
    assert exit_fill("long", 100, 106, 97, 98, 105) == (98, "stop loss hit")       # both hit: stop first
    assert exit_fill("long", 96, 97, 95, 98, 105) == (96, "stop loss hit")         # gap through the stop
    px, why = exit_fill("long", 100, 100, 97, 98, 105, slippage=0.001)
    assert why == "stop loss hit" and abs(px - 98 * 0.999) < 1e-9
    # short, stop 102, target 95
    assert exit_fill("short", 100, 101, 94, 102, 95) == (95, "take profit hit")
    assert exit_fill("short", 100, 103, 94, 102, 95) == (102, "stop loss hit")
    assert exit_fill("short", 104, 105, 103, 102, 95) == (104, "stop loss hit")


def test_backtest_replay_spot_and_futures():
    import dataclasses
    from backtest import Options, run_backtest
    up_l, up_h = _synthetic_candles(drift=0.0004)
    dn_l, dn_h = _synthetic_candles(drift=-0.0004, seed=11)
    start = up_l.index[80 * 24]   # 80 days of warm-up for the daily EMAs

    cfg = dataclasses.replace(Config(), market_type="spot", mode="paper", loop_minutes=60, council_candidates=1,
                              scan_min_score=2.0, paper_start_balance=1000, fee_rate=0.001, cooldown_hours=6,
                              max_trades_per_day=4, daily_loss_limit_pct=0.03)
    s, trades, curve = run_backtest(cfg, {"UP/USDT": (up_l, up_h), "DOWN/USDT": (dn_l, dn_h)},
                                    Options(slippage=0.0005), start=start, log=lambda *a: None)
    assert trades, s
    assert all(t["side"] == "long" for t in trades)                      # spot is long-only
    assert {t["symbol"] for t in trades} == {"UP/USDT"}, {t["symbol"] for t in trades}  # downtrend never bought
    # the books balance: end equity = start + every trade's P&L, and fees were charged
    assert abs(s["end_equity"] - (1000 + sum(t["pnl"] for t in trades))) < 1e-3
    assert s["fees_paid"] > 0 and s["trades"] == len(trades) and len(curve) == len(up_l) - 80 * 24
    for t in trades:
        if t["exit_reason"] == "take profit hit":
            assert t["pnl"] > 0 and t["exit"] == t["take_profit"]
        elif t["exit_reason"] == "stop loss hit":
            assert t["pnl"] < 0
        assert t["opened_at"] < t["closed_at"]
        assert abs(t["entry"] - t["stop_loss"]) / t["entry"] <= cfg.max_stop_loss_pct + 1e-9
    days = {}
    for t in trades:
        days[t["opened_at"][:10]] = days.get(t["opened_at"][:10], 0) + 1
    assert max(days.values()) <= cfg.max_trades_per_day                   # the real RiskManager limits applied
    assert s["max_drawdown_pct"] <= 0

    # futures with shorts: the downtrending pair is shorted
    fcfg = futures_cfg(loop_minutes=60, council_candidates=2, scan_min_score=2.0, paper_start_balance=1000,
                       leverage=5, max_leverage=10, min_leverage=1, risk_based_sizing=True, risk_per_trade_pct=0.01,
                       max_risk_per_trade_pct=0.015, max_total_risk_pct=0.06, max_trades_per_day=4)
    s, trades, _ = run_backtest(fcfg, {"UP/USDT:USDT": (up_l, up_h), "DOWN/USDT:USDT": (dn_l, dn_h)},
                                Options(), start=start, log=lambda *a: None)
    sides = {(t["symbol"], t["side"]) for t in trades}
    assert ("DOWN/USDT:USDT", "short") in sides and ("UP/USDT:USDT", "long") in sides, sides
    assert abs(s["end_equity"] - (1000 + sum(t["pnl"] for t in trades))) < 1e-3
    assert all(1 <= t["leverage"] <= 10 for t in trades)


def test_market_filter_rule_and_regime():
    import dataclasses
    from scanner import market_regime
    up_l, up_h = _synthetic_candles(drift=0.0004)
    dn_l, dn_h = _synthetic_candles(drift=-0.0004, seed=11)
    assert market_regime(add_indicators(up_h)) == "up" and market_regime(add_indicators(dn_h)) == "down"
    assert market_regime(add_indicators(up_h).iloc[:30]) is None          # too short to judge

    buy = {"action": "BUY", "confidence": 0.8, "position_size_pct": 0.05, "stop_loss": 98, "take_profit": 105}
    off = RiskManager(dataclasses.replace(Config(), market_type="spot", market_filter=False))
    on = RiskManager(dataclasses.replace(Config(), market_type="spot", market_filter=True))
    a, note = off.check(buy, 100.0, fresh_state(), 1000, market={"market_regime": "down"})
    assert a["action"] == "BUY", note                                     # filter off: unchanged behaviour
    a, note = on.check(buy, 100.0, fresh_state(), 1000, market={"market_regime": "down"})
    assert a["action"] == "HOLD" and "market filter" in note and "downtrend" in note
    for regime in ("up", "mixed", None):
        a, note = on.check(buy, 100.0, fresh_state(), 1000, market={"market_regime": regime})
        assert a["action"] == "BUY", (regime, note)
    fon = RiskManager(futures_cfg(market_filter=True))
    short = {"action": "SHORT", "confidence": 0.8, "position_size_pct": 0.05, "stop_loss": 101.5, "take_profit": 96}
    a, note = fon.check(short, 100.0, fresh_state(), 1000, market={"market_regime": "up"})
    assert a["action"] == "HOLD" and "no new shorts" in note
    a, note = fon.check(short, 100.0, fresh_state(), 1000, market={"market_regime": "down"})
    assert a["action"] == "SHORT", note


def test_drawdown_limit_and_resume():
    import tempfile
    import executor
    import main as bot_main
    bot_main.make_executor = executor.make_executor   # earlier tests swap in fake exchanges
    tmp = tempfile.mkdtemp()
    cfg = Config()
    cfg.mode, cfg.market_type, cfg.llm_provider, cfg.gemini_api_key = "paper", "spot", "gemini", "unused"
    cfg.state_file, cfg.decisions_file = os.path.join(tmp, "state.json"), os.path.join(tmp, "d.jsonl")
    cfg.max_drawdown_pct = 0.10
    bot = bot_main.Bot(cfg)
    bot.executor.ex = None
    bot.executor.price = lambda symbol=None: 100.0

    bot.check_drawdown()                                   # first look: peak = 1000, nothing happens
    assert bot.state["peak_equity"] == 1000 and not bot.state.get("halted")
    bot.state["paper_balance"] = 920.0
    bot.check_drawdown()                                   # -8%: under the 10% limit
    assert not bot.state.get("halted") and bot.state["peak_equity"] == 1000
    bot.state["paper_balance"] = 890.0
    bot.check_drawdown()                                   # -11%: paused
    h = bot.state["halted"]
    assert h["drawdown_pct"] == 11.0 and h["peak"] == 1000
    assert "drawdown limit" in bot.entries_blocked()
    buy = {"action": "BUY", "confidence": 0.8, "position_size_pct": 0.05, "stop_loss": 98, "take_profit": 105}
    bot.state["daily"]["start_equity"] = 890.0
    a, note = bot.risk.check(buy, 100.0, bot.state, 890.0, symbol="BTC/USDT")
    assert a["action"] == "HOLD" and "--resume" in note
    with open(cfg.state_file) as f:
        assert json.load(f)["halted"]["drawdown_pct"] == 11.0    # survives a restart

    bot.resume()
    assert not bot.state.get("halted") and bot.state["peak_equity"] == 890.0
    a, note = bot.risk.check(buy, 100.0, bot.state, 890.0, symbol="BTC/USDT")
    assert a["action"] == "BUY", note

    cfg.max_drawdown_pct = 0                               # 0 = off
    bot.state["paper_balance"] = 100.0
    bot.check_drawdown()
    assert not bot.state.get("halted")


def test_backtest_market_filter_drawdown_and_walk_forward():
    import dataclasses
    from backtest import Options, prepare, run_backtest, simulate, walk_forward
    up_l, up_h = _synthetic_candles(drift=0.0004)
    dn_l, dn_h = _synthetic_candles(drift=-0.0004, seed=11)
    start = up_l.index[80 * 24]
    base = dataclasses.replace(Config(), market_type="spot", mode="paper", loop_minutes=60, council_candidates=1,
                               scan_min_score=2.0, paper_start_balance=1000, fee_rate=0.001, max_drawdown_pct=0,
                               market_filter_symbol="BTC/USDT", max_trades_per_day=4)
    data = {"UP/USDT": (up_l, up_h), "BTC/USDT": (dn_l, dn_h)}      # BTC falling, UP rising
    quiet = lambda *a: None

    s_off, t_off, _ = run_backtest(base, data, Options(), start=start, log=quiet)
    assert any(t["symbol"] == "UP/USDT" for t in t_off)
    s_on, t_on, _ = run_backtest(dataclasses.replace(base, market_filter=True), data, Options(), start=start, log=quiet)
    assert t_on == [] and any("market filter" in k for k in s_on["rejected_by_risk_rules"]), s_on

    # a tiny drawdown limit pauses new entries; nothing opens after the pause
    s_dd, t_dd, _ = run_backtest(dataclasses.replace(base, max_drawdown_pct=0.002), data, Options(), start=start, log=quiet)
    pause = s_dd["drawdown_pause"]
    assert pause and all(t["opened_at"] <= pause["time"] for t in t_dd), (pause, t_dd[-1:])
    assert any("drawdown" in k for k in s_dd["rejected_by_risk_rules"])

    # walk-forward: settings are chosen on earlier segments only, then scored on the next one
    prep = prepare(base, {"UP/USDT": (up_l, up_h)}, start)
    grid = {"stop_atr": (1.5, 2.0), "rr": (2.0, 3.0), "scan_min_score": (2.0,), "market_filter": (False,)}
    wf = walk_forward(base, prep, Options(), segments=3, grid=grid, min_trades=1, log=quiet)
    folds = [f for f in wf["folds"] if f.get("chosen")]
    assert wf["combinations"] == 4 and len(wf["folds"]) == 2 and folds
    for f in folds:
        assert f["train_period"][1] == f["test_period"][0] and f["train_period"][0] == str(prep.grid[0])
        c = f["chosen"]
        again = simulate(dataclasses.replace(base, scan_min_score=c["scan_min_score"]), prep,
                         Options(stop_atr=c["stop_atr"], rr=c["rr"]),
                         (pd.Timestamp(f["test_period"][0]), pd.Timestamp(f["test_period"][1])))[0]
        assert again["total_return_pct"] == f["test"]["return_pct"]       # scored on the unseen segment
    expect = (np.prod([1 + f["test"]["return_pct"] / 100 for f in folds]) - 1) * 100
    assert abs(wf["out_of_sample_return_pct"] - expect) < 1e-2


def test_performance_report():
    import report
    trades = [{"symbol": "A/USDT", "side": "long", "pnl": 5.0, "entry_confidence": 0.85, "exit_reason": "take profit hit",
               "opened_at": "2026-02-01T10:00:30+00:00", "closed_at": "2026-02-01T15:00:00+00:00", "mode": "paper"},
              {"symbol": "B/USDT", "side": "long", "pnl": -2.0, "entry_confidence": 0.7, "exit_reason": "stop loss hit",
               "opened_at": "2026-02-02T10:00:00+00:00", "closed_at": "2026-02-02T12:00:00+00:00", "mode": "paper"},
              {"symbol": "A/USDT", "side": "long", "pnl": -1.0, "entry_confidence": 0.95, "exit_reason": "stop loss hit",
               "opened_at": "2026-02-03T10:00:00+00:00", "closed_at": "2026-02-03T11:00:00+00:00", "mode": "paper"}]
    decisions = [{"time": "2026-02-01T10:00:00+00:00", "symbol": "A/USDT", "executed": {"action": "BUY"},
                  "council": {"judge": {"winning_side": "bull"}}}]
    s = report.trade_stats(trades, decisions)
    assert s["trades"] == 3 and s["total_pnl"] == 2.0 and s["profit_factor"] == round(5 / 3, 3)
    assert s["by_confidence"]["0.8-0.9"]["wins"] == 1 and s["by_symbol"]["A/USDT"]["pnl"] == 4.0
    assert s["by_debate_winner"]["bull"]["trades"] == 1 and s["by_debate_winner"]["unknown"]["trades"] == 2

    # mechanical replay in R: a rising market hits the target, a falling one the stop
    up_l, _ = _synthetic_candles(drift=0.002)
    dn_l, _ = _synthetic_candles(drift=-0.002, seed=11)
    t0 = str(up_l.index[500])
    c_up = {"time": t0, "symbol": "UP", "side": "long", "price": float(up_l["close"].iloc[500]), "atr_pct": 0.8}
    r, how = report.replay_r(c_up, up_l, 1.5, 2.0, 0.001)
    assert how == "target" and abs(r - 2.0) < 1e-6, (r, how)
    c_dn = {**c_up, "symbol": "DN", "price": float(dn_l["close"].iloc[500])}
    r, how = report.replay_r(c_dn, dn_l, 1.5, 2.0, 0.001)
    assert how == "stop" and -1.3 < r < -0.9, (r, how)
    assert report.replay_r(c_up, None, 1.5, 2.0, 0.001) == (None, "no data")

    # candidates from decisions.jsonl: taken vs skipped, failed Judges and scan-only lines ignored
    def meeting(sym, action, reasoning="ok"):
        return {"time": t0, "symbol": sym, "price": c_up["price"] if sym == "UP" else c_dn["price"],
                "scanner": {"this_pair": {"symbol": sym, "direction": "long", "score": 3}},
                "market": {"indicators": {"1h": {"atr_pct": 0.8}}},
                "council": {"judge": {"action": action, "reasoning": reasoning}}, "executed": {"action": action}}
    rows = [meeting("UP", "BUY"), meeting("DN", "HOLD"), meeting("DN", "HOLD", "Judge failed: quota"),
            {"type": "scan_only", "time": t0}]
    cands = report.candidate_meetings(rows, "1h")
    assert [(c["symbol"], c["taken"]) for c in cands] == [("UP", True), ("DN", False)]
    jv = report.judge_vs_scanner(cands, {"UP": up_l, "DN": dn_l}, 1.5, 2.0, 0.001)
    assert jv["taken"]["count"] == 1 and jv["taken"]["avg_R"] > 1.9 and jv["skipped"]["avg_R"] < -0.9
    assert "not enough" in jv["verdict"]


def test_lean_council():
    import dataclasses

    class Lean(FakeClient):
        def create(self, model, max_tokens, system, messages):
            if "MARKET ANALYST" in system:
                self.calls.append(model)
                body = {"technical": {"bias": "bullish", "score": 0.6, "summary": "up"},
                        "news": {"sentiment": "neutral", "score": 0.1, "summary": "quiet"},
                        "bull": {"thesis": "trend", "conviction": 0.7},
                        "bear": {"thesis": "late", "conviction": 0.3, "recommendation": "stay_flat"}}
                return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(body))])
            return super().create(model, max_tokens, system, messages)

    cfg = dataclasses.replace(Config(), council_mode="lean", analyst_model="a", judge_model="j", judge_second_look=True)
    client = Lean()
    out = run_council(client, cfg, {"symbol": "BTC/USDT", "price": 100, "change_24h_pct": 1}, {}, {"position": None})
    assert client.calls == ["a", "j"], client.calls                     # 2 AI calls, no second look
    assert out["judge"]["action"] == "BUY" and out["council_mode"] == "lean"
    assert out["technical"]["bias"] == "bullish" and out["bull"]["conviction"] == 0.7
    assert out["bear"]["recommendation"] == "stay_flat"
    # the risk rules' confluence check still sees the four reports
    rm = RiskManager(dataclasses.replace(Config(), market_type="spot"))
    a, note = rm.check(out["judge"], 100.0, fresh_state(), 1000, council=out)
    assert a["action"] in ("BUY", "HOLD"), note

    class Broken(FakeClient):
        def create(self, **kw):
            raise RuntimeError("boom")
    out = run_council(Broken(), cfg, {"symbol": "BTC/USDT", "price": 100, "change_24h_pct": 1}, {}, {"position": None})
    assert out["judge"]["action"] == "HOLD" and "error" in out["technical"] and "error" in out["bull"]


def test_loss_streak_brake_and_correlation_limit():
    import dataclasses
    from risk import return_correlation
    buy = {"action": "BUY", "confidence": 0.8, "position_size_pct": 0.05, "stop_loss": 98, "take_profit": 105}
    rm = RiskManager(dataclasses.replace(Config(), market_type="spot", loss_streak_n=3, loss_streak_size_mult=0.5,
                                         max_correlated=1, correlation_threshold=0.7))
    a, _ = rm.check(buy, 100.0, {**fresh_state(), "loss_streak": 2}, 1000)
    full = a["size_pct"]
    a, _ = rm.check(buy, 100.0, {**fresh_state(), "loss_streak": 3}, 1000)
    assert abs(a["size_pct"] - full * 0.5) < 1e-12                         # half size after 3 losses
    a, note = rm.check(buy, 100.0, fresh_state(), 1000, market={"correlated_open": 1})
    assert a["action"] == "HOLD" and "moving with this pair" in note
    a, note = rm.check(buy, 100.0, fresh_state(), 1000, market={"correlated_open": 0})
    assert a["action"] == "BUY", note
    fut = RiskManager(futures_cfg(loss_streak_n=2, loss_streak_size_mult=0.5, leverage=5, max_leverage=10,
                                  min_leverage=1, risk_based_sizing=True, risk_per_trade_pct=0.01,
                                  max_risk_per_trade_pct=0.015, max_total_risk_pct=0.06))
    short = {"action": "SHORT", "confidence": 0.8, "risk_pct": 0.006, "leverage": 10, "stop_loss": 101.5, "take_profit": 96}
    a1, _ = fut.check(short, 100.0, fresh_state(), 1000)
    a2, _ = fut.check(short, 100.0, {**fresh_state(), "loss_streak": 2}, 1000)
    assert abs(a2["risk_pct"] - a1["risk_pct"] * 0.5) < 1e-9, (a1, a2)

    rng = np.random.default_rng(3)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    twin = base * (1 + rng.normal(0, 0.0005, 300))
    other = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    assert return_correlation(base, twin) > 0.9 and abs(return_correlation(base, other)) < 0.3
    assert return_correlation(base[:10], twin[:10]) is None


def test_live_breakeven_trailing_and_time_stop():
    import tempfile
    from datetime import datetime, timedelta, timezone
    import executor
    import main as bot_main
    bot_main.make_executor = executor.make_executor
    tmp = tempfile.mkdtemp()
    cfg = Config()
    cfg.mode, cfg.market_type, cfg.llm_provider, cfg.gemini_api_key = "paper", "spot", "gemini", "unused"
    cfg.state_file, cfg.decisions_file = os.path.join(tmp, "state.json"), os.path.join(tmp, "d.jsonl")
    cfg.breakeven_r, cfg.trail_atr, cfg.max_hold_hours, cfg.fee_rate = 1.0, 0, 0, 0.001
    bot = bot_main.Bot(cfg)
    bot.executor.ex = None
    px = {"v": 100.0}
    bot.executor.price = lambda symbol=None: px["v"]
    scfg = bot.for_symbol("ETH/USDT")
    a = {"side": "long", "size_pct": 0.05, "stop_loss": 98.0, "take_profit": 106.0, "atr_pct": 1.0}
    bot.open_position(a, 100.0, {}, scfg)
    pos = bot.positions[0]
    entry = pos["entry_price"]
    px["v"] = entry + 1.0
    bot.check_exits()
    assert pos["stop_loss"] == 98.0                                         # +0.5R: not yet
    px["v"] = entry + 2.2
    bot.check_exits()
    be = pos["stop_loss"]
    assert be > entry and abs(be - entry * 1.002) < 1e-6                   # entry + both fees
    px["v"] = entry + 1.0
    bot.check_exits()
    assert pos["stop_loss"] == be                                           # never moves back down
    px["v"] = be - 0.01
    bot.check_exits()
    assert not bot.positions and bot.state["trades"][-1]["exit_reason"] == "stop loss hit"
    assert abs(bot.state["trades"][-1]["pnl"]) < 0.05                      # ~break-even after fees

    # trailing: the stop follows the best price by 2 x the entry ATR
    cfg.breakeven_r, cfg.trail_atr = 0, 2.0
    bot.open_position(a, 100.0, {}, scfg)
    pos = bot.positions[0]
    px["v"] = pos["entry_price"] * 1.05
    bot.check_exits()
    assert abs(pos["stop_loss"] - (px["v"] - 0.02 * pos["entry_price"])) < 1e-6, pos["stop_loss"]
    s1 = pos["stop_loss"]
    px["v"] *= 0.99
    bot.check_exits()
    assert pos["stop_loss"] == s1                                           # trailing never loosens
    pos["adds"] = 1
    px["v"] = pos["entry_price"] * 1.055
    bot.check_exits()
    assert pos["stop_loss"] == s1                                           # after an ADD the stop stays put

    # time stop and the losing-streak counter
    cfg.trail_atr, cfg.max_hold_hours = 0, 24
    pos["opened_at"] = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")
    bot.check_exits()
    assert not bot.positions and bot.state["trades"][-1]["exit_reason"] == "time stop"
    assert bot.state["loss_streak"] == 0                                    # that one was a win
    bot.open_position(a, 100.0, {}, scfg)
    px["v"] = 90.0
    bot.check_exits()
    assert bot.state["loss_streak"] == 1


def test_backtest_trade_management_and_ideas():
    import dataclasses
    from backtest import Options, compare_variants, prepare, print_compare, run_compare, simulate
    up_l, up_h = _synthetic_candles(drift=0.0004)
    dn_l, dn_h = _synthetic_candles(drift=-0.0004, seed=11)
    flat_l, flat_h = _synthetic_candles(drift=0.0, seed=5)
    start = up_l.index[80 * 24]
    cfg = dataclasses.replace(Config(), market_type="spot", mode="paper", loop_minutes=60, council_candidates=2,
                              scan_min_score=2.0, paper_start_balance=1000, fee_rate=0.001, max_trades_per_day=6,
                              market_filter_symbol="BTC/USDT", max_drawdown_pct=0)
    prep = prepare(cfg, {"UP/USDT": (up_l, up_h), "DOWN/USDT": (dn_l, dn_h), "FLAT/USDT": (flat_l, flat_h)},
                   start, log=lambda *a: None)

    def books(s, trades):
        assert abs(s["end_equity"] - (1000 + sum(t["pnl"] for t in trades))) < 1e-3, s["end_equity"]

    base, bt, _ = simulate(cfg, prep, Options())
    books(base, bt)
    for opts in (Options(breakeven_r=1.0), Options(trail_atr=2.0, rr=6.0), Options(max_hold_hours=12),
                 Options(partial_r=1.0), Options(maker_entry=True, bnb_discount=0.25), Options(range_mode=True),
                 Options(avg_adds=3, avg_step_atr=1.0)):
        s, trades, _ = simulate(cfg, prep, opts)
        books(s, trades)
    s, trades, _ = simulate(cfg, prep, Options(max_hold_hours=12))
    assert all(t["hours"] <= 13 for t in trades) and any(t["exit_reason"] == "time stop" for t in trades)
    s, trades, _ = simulate(cfg, prep, Options(maker_entry=True, bnb_discount=0.25))
    assert s["fees_paid"] < base["fees_paid"]
    s, trades, _ = simulate(cfg, prep, Options(partial_r=1.0))
    assert any(t["partial"] for t in trades)
    s, trades, _ = simulate(cfg, prep, Options(breakeven_r=1.0))
    assert any(abs(t["pnl"]) < 0.5 and t["exit_reason"] == "stop loss hit" for t in trades)   # break-even stop-outs
    s, trades, _ = simulate(cfg, prep, Options(avg_adds=3, avg_step_atr=1.0))
    assert s["settings"]["averaging_down"]["adds_done"] > 0 and any(t["adds"] for t in trades)
    s, trades, _ = simulate(cfg, prep, Options(range_mode=True))
    assert s["settings"]["range_mode"]
    s, trades, _ = simulate(dataclasses.replace(cfg, loss_streak_n=1, loss_streak_size_mult=0.5), prep, Options())
    books(s, trades)
    # an add and the take profit never fill in the same candle (the high may have come before the low)
    s, trades, _ = simulate(cfg, prep, Options(avg_adds=1, avg_step_atr=0.01))
    assert any(t["adds"] for t in trades)
    assert all(t["hours"] > 1 for t in trades if t["adds"] and t["exit_reason"] == "take profit hit")
    rows = run_compare(cfg, prep)
    assert len(rows) == len(compare_variants(cfg)) and all(len(h) == 2 for _, _, h, _ in rows)
    print_compare(rows)


def test_backtest_entry_rules():
    import dataclasses
    from backtest import ENTRY_RULES, Options, entry_signals, prepare, run_entries, simulate
    up, dn = _synthetic_candles(drift=0.0004), _synthetic_candles(drift=-0.0004, seed=11)
    start = up[0].index[80 * 24]
    cfg = dataclasses.replace(Config(), market_type="spot", mode="paper", loop_minutes=60, scan_min_score=2.0,
                              fee_rate=0.001, market_filter_symbol="BTC/USDT", max_drawdown_pct=0)
    prep = prepare(cfg, {"UP/USDT": up, "DOWN/USDT": dn}, start, log=lambda *a: None)
    assert entry_signals(prep, "scanner") is prep

    # no look-ahead: candles after a cut-off must not change any signal before it
    cut = up[0].index[95 * 24]
    def garbled(pair):
        l, h = pair[0].copy(), pair[1].copy()
        l.loc[l.index > cut, ["open", "high", "low", "close"]] *= 3
        h.loc[h.index >= cut.normalize(), ["open", "high", "low", "close"]] *= 3
        return l, h
    prep2 = prepare(cfg, {"UP/USDT": garbled(up), "DOWN/USDT": garbled(dn)}, start, log=lambda *a: None)
    for rule in ("breakout", "strength", "dip"):
        a, b = entry_signals(prep, rule).signals, entry_signals(prep2, rule).signals
        before = [t for t in a if t <= cut]
        assert all(a[t]["ranked"] == b[t]["ranked"] for t in before), rule
        assert any(a[t]["ranked"] for t in before), rule

    for t, sig in entry_signals(prep, "breakout").signals.items():
        for _, sym, side, i, _ in sig["ranked"]:
            x = prep.series[sym]
            assert side == "long" and x.c[i] > x.h[i - 480:i].max()          # above the prior 20 days
    ranked = [r for sig in entry_signals(prep, "strength").signals.values() for r in sig["ranked"]]
    assert {r[1] for r in ranked if prep.series[r[1]].c[r[3]] <= prep.series[r[1]].c[r[3] - 720]} == set()
    r1 = simulate(cfg, entry_signals(prep, "random", seed=1, prob=0.05), Options())[1]
    assert r1 and r1 == simulate(cfg, entry_signals(prep, "random", seed=1, prob=0.05), Options())[1]
    # futures: shorts are the mirror image, and need ALLOW_SHORTS
    fcfg = futures_cfg(loop_minutes=60, scan_min_score=2.0, leverage=5, max_leverage=10, min_leverage=1,
                       risk_based_sizing=True, risk_per_trade_pct=0.01, max_risk_per_trade_pct=0.015,
                       max_total_risk_pct=0.06, max_drawdown_pct=0)
    fprep = prepare(fcfg, {"UP/USDT:USDT": up, "DOWN/USDT:USDT": dn}, start, log=lambda *a: None)
    for rule in ("breakout", "strength", "dip"):
        rows = [r for sig in entry_signals(fprep, rule).signals.values() for r in sig["ranked"]]
        assert any(r[2] == "short" for r in rows), rule
    for _, sym, side, i, _ in [r for sig in entry_signals(fprep, "breakout").signals.values() for r in sig["ranked"]]:
        x = fprep.series[sym]
        assert x.c[i] > x.h[i - 480:i].max() if side == "long" else x.c[i] < x.l[i - 480:i].min()
    ft = simulate(fcfg, entry_signals(fprep, "random", 1, 0.05, 0.5), Options())[1]
    assert {t["side"] for t in ft} == {"long", "short"}
    assert all(abs(t["r"]) < 1.5 for t in ft if t["exit_reason"] == "stop loss hit")       # a stop costs ~1R
    assert not any(t["exit_reason"] == "liquidated" for t in ft)                          # the stop fills first
    rows = run_entries(cfg, prep, runs=5)
    assert len(rows) == 2 * len(ENTRY_RULES)
    assert all(0 <= r["beats_random_pct"] <= 100 for r in rows if r["trades"])


def test_only_one_copy_can_run():
    """Two real processes: the second is refused, and the lock goes away when the first is killed."""
    import subprocess
    import tempfile
    import main as bot_main
    state = os.path.join(tempfile.mkdtemp(), "state.json")
    here = os.path.dirname(os.path.abspath(__file__))
    hold = ("import sys, time; sys.path.insert(0, sys.argv[1]); import main; "
            "f = main.lock_state(sys.argv[2]); print('locked', flush=True); time.sleep(120)")
    p = subprocess.Popen([sys.executable, "-c", hold, here, state], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "locked"
        try:
            bot_main.lock_state(state)
            raise AssertionError("a second copy got the lock")
        except bot_main.AlreadyRunning as exc:
            assert "process" in str(exc) and "started" in str(exc)
        # the real command line: refused before a Bot exists, so nothing is written
        env = {**os.environ, "MODE": "paper", "STATE_FILE": state}
        r = subprocess.run([sys.executable, os.path.join(here, "main.py"), "--once"], cwd=here, env=env,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and "already running" in r.stderr and not os.path.exists(state), r.stderr
        bot_main.lock_state(state + "2").close()                      # another state file is independent
    finally:
        p.kill()
        p.wait()
    for _ in range(50):                                               # Windows may release it a moment later
        try:
            bot_main.lock_state(state).close()
            break
        except bot_main.AlreadyRunning:
            time.sleep(0.1)
    else:
        raise AssertionError("the lock survived a killed process")


class FakeCandleExchange:
    """Serves synthetic candles the way Binance does at `now_ms`: the last one is still forming."""

    def __init__(self, data):
        self.data, self.now_ms = data, 0
        self.markets = {s: {"active": True, "quote": "USDT", "swap": True, "linear": True, "settle": "USDT",
                            "base": s.split("/")[0], "info": {"underlyingType": "COIN"}} for s in data}

    def load_markets(self):
        return self.markets

    def fetch_tickers(self):
        return {s: {"last": 1.0, "quoteVolume": 1e9, "percentage": 0.0} for s in self.data}

    def fetch_ohlcv(self, symbol, timeframe="1h", limit=500, since=None):
        df = self.data[symbol][0 if timeframe == "1h" else 1]
        ms = df.index.as_unit("ms").asi8
        n = int((ms <= self.now_ms).sum())
        return [[int(ms[i]), *map(float, df.iloc[i][["open", "high", "low", "close", "volume"]])]
                for i in range(max(n - limit, 0), n)]


def test_breakout_strategy_matches_backtest():
    import dataclasses
    import tempfile
    import breakout
    import executor
    import main as bot_main
    from backtest import entry_signals, prepare
    bot_main.make_executor = executor.make_executor
    data = {"UP/USDT:USDT": _synthetic_candles(drift=0.0004), "DOWN/USDT:USDT": _synthetic_candles(drift=-0.0004, seed=11)}
    start = data["UP/USDT:USDT"][0].index[80 * 24]
    tmp = tempfile.mkdtemp()
    cfg = futures_cfg(timeframe="1h", loop_minutes=60, leverage=20, max_leverage=50, min_leverage=10,
                      risk_based_sizing=True, risk_per_trade_pct=0.01, max_risk_per_trade_pct=0.015,
                      max_total_risk_pct=0.06, max_stop_loss_pct=0.03, mode="paper", llm_provider="gemini",
                      gemini_api_key="", market_filter_symbol="BTC/USDT", paper_start_balance=1000,
                      state_file=os.path.join(tmp, "state.json"), decisions_file=os.path.join(tmp, "decisions.jsonl"))
    cfg.use_strategy("breakout")
    cfg.use_strategy("breakout")                                         # applying it twice changes nothing
    assert cfg.state_file.endswith("state-breakout.json") and cfg.decisions_file.endswith("decisions-breakout.jsonl")
    assert cfg.live_file.endswith("live-breakout.json")

    # every signal of the live code equals the backtest's, candle by candle
    prep = prepare(cfg, data, start, log=lambda *a: None)
    ex = FakeCandleExchange(data)
    want = {t: sorted((r[1], r[2], round(r[0] - 1000, 9)) for r in sig["ranked"])
            for t, sig in entry_signals(prep, "breakout").signals.items()}
    hits = [t for t in want if want[t]]
    quiet = [t for t in want if not want[t]][:40]
    assert {side for t in hits for _, side, _ in want[t]} == {"long", "short"}
    for t in hits + quiet:
        ex.now_ms = int(t.timestamp() * 1000) + breakout.HOUR_MS + 20_000    # 20 s after this candle closed
        _, got, checked = breakout.find_signals(ex, cfg, ex.now_ms)
        assert checked == 2 and sorted((s["symbol"], s["side"], round(s["strength"], 9)) for s in got) == want[t], t

    # the bot: opens without any AI client, stop 1.5 ATR / trail 3 ATR, through the normal risk rules
    real_ex, bot_main.make_data_exchange = bot_main.make_data_exchange, lambda c: ex
    try:
        bot = bot_main.Bot(cfg)
        assert bot.client is None and bot.judge_client is None
        bot.executor.ex = None
        t = hits[0]
        sym, side, _ = want[t][0]
        close = float(data[sym][0].loc[t, "close"])
        bot.executor.price = lambda symbol=None: close
        ex.now_ms = int(t.timestamp() * 1000) + breakout.HOUR_MS
        bot.breakout_cycle(ex.now_ms + 11 * 60_000)                      # 11 min late: skipped, not chased
        assert not bot.positions
        bot.state.pop("breakout_candle")
        bot.breakout_cycle(ex.now_ms + 20_000)
        assert len(bot.positions) == 1, bot.state["recent_decisions"]
        pos, d = bot.positions[0], 1 if side == "long" else -1
        i = prep.series[sym].pos[t]
        atr = prep.series[sym].atr[i]
        assert pos["side"] == side and pos["trail_atr"] == 3.0
        assert abs(abs(close - pos["stop_loss"]) - 1.5 * atr) < 1e-3 * atr
        assert pos["risk_pct"] <= cfg.max_risk_per_trade_pct
        bot.breakout_cycle(ex.now_ms + 40_000)                           # the same candle is never traded twice
        assert len(bot.positions) == 1
        stop = pos["stop_loss"]
        bot.executor.price = lambda symbol=None: close + d * 4 * atr     # 4 ATR in profit: stop 3 ATR behind
        bot.check_exits()
        assert abs(pos["stop_loss"] - (close + d * atr)) < 2e-3 * atr and (pos["stop_loss"] - stop) * d > 0
        bot.executor.price = lambda symbol=None: close
        bot.check_exits()
        assert not bot.positions and bot.state["trades"][-1]["exit_reason"] == "stop loss hit"
        bot.state["halted"] = {"drawdown_pct": 20}                       # the drawdown pause blocks it as well
        bot.state.pop("breakout_candle")
        bot.state["cooldowns"] = {}
        bot.breakout_cycle(ex.now_ms + 20_000)
        assert not bot.positions and "drawdown" in bot.state["recent_decisions"][-1]["note"]
        import dashboard
        assert dashboard.read_meetings(cfg.decisions_file)[0]["executed"] in ("BUY", "SHORT")

        # paper only, futures 1h only
        for kw in ({"mode": "live", "confirm_live": bot_main.LIVE_PHRASE}, {"mode": "testnet"},
                   {"market_type": "spot"}, {"timeframe": "4h"}):
            try:
                bot_main.Bot(dataclasses.replace(cfg, **kw))
                raise AssertionError(f"breakout started with {kw}")
            except SystemExit as exc:
                assert "breakout strategy" in str(exc)
    finally:
        bot_main.make_data_exchange = real_ex


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All offline tests passed.")
