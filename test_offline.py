"""Offline self-test: no network, no API keys, no orders.

    python test_offline.py
"""
import json
import os
import types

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
    import main as bot_main
    bot = bot_main.Bot(Config())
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All offline tests passed.")
