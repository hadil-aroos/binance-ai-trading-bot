# Binance 5-Agent AI Trading Bot

A Binance trading bot where five AI agents debate every trade: spot (long-only) or USDT-M perpetual
futures (isolated margin, leverage, long AND short) with `MARKET_TYPE=futures`. Runs on Google Gemini (free tier) by
default, or on Claude (Anthropic API) by setting `LLM_PROVIDER=anthropic`.

```
             market data + indicators + patterns        headlines + Fear&Greed + funding/OI
                         |                                          |
                 [1] TECHNICAL ANALYST                      [2] NEWS ANALYST
                   (neutral chart read)                 (neutral sentiment read)
                         \__________________________________________/
                                         |
                    [3] BULL ADVOCATE         [4] BEAR ADVOCATE
                    names bullish patterns    names bearish patterns
                    + why, proposes a long    + why, says stay flat / close
                                         |
                                  [5] JUDGE (head trader)
                       BUY / CLOSE / ADJUST_STOP / HOLD + size, SL, TP
                                         |
                              RISK MANAGER (hard-coded rules)
                                         |
                       EXECUTOR: paper | Binance testnet | Binance live
```

**Multi-pair:** each cycle a rule-based scanner (`scanner.py`, no AI calls) ranks every liquid
Binance USDT pair for long setups (trend on both timeframes, momentum, pullbacks, volume, patterns,
volatility vs the max stop). Only the top `COUNCIL_CANDIDATES` pairs scoring at least
`SCAN_MIN_SCORE` go to the council; if none qualify the council is skipped and no AI quota is spent.
While a position is open the council meets on that pair to manage it (one position at a time).
Set `SCAN_ALL=false` to trade only `SYMBOL`. `python main.py --scan` prints the ranking.

Each cycle (default every 240 min) the council meets. Between cycles the bot checks the price
every 30 s and closes the position automatically if the stop loss or take profit is hit. The
Judge can also close a trade early or trail the stop up at any meeting.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # add GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
python main.py --check-llm  # test the key, list the models it can use
python main.py --once     # one council meeting in paper mode
python main.py            # run continuously
python dashboard.py       # in a second terminal: http://127.0.0.1:8050
```

## Run it 24/7

The bot only runs while its computer is awake. To keep it running with the laptop closed, put it on a
small Linux server: see [deploy/VPS_GUIDE.md](deploy/VPS_GUIDE.md) (upload script, one-command setup,
systemd services that start on boot and restart on crashes, dashboard over an SSH tunnel).

## Going live

Before real money, follow [deploy/LIVE_CHECKLIST.md](deploy/LIVE_CHECKLIST.md): Telegram alerts, 1-2 weeks on
Binance Demo Trading, then a small live amount at low leverage. Live futures positions get real stop and
target orders on Binance, a fail-safe close if those cannot be placed, and a startup check against the exchange.

## Modes

| Mode | What happens | Keys |
|---|---|---|
| `paper` (default) | Simulated fills on live Binance prices, with fees | AI key only (Gemini or Anthropic) |
| `testnet` | Real orders on Binance Spot Testnet (fake funds) | Testnet keys from testnet.binance.vision |
| `live` | Real money | Real keys + `CONFIRM_LIVE=I_UNDERSTAND_THE_RISKS` |

Run paper for a few weeks, then testnet, and review `decisions.jsonl` before ever going live.
For live keys: enable spot trading only, **disable withdrawals**, and whitelist your IP.

## Futures (MARKET_TYPE=futures)

- Trades Binance USDT-M perpetuals with isolated margin at a fixed `LEVERAGE` (default 3x, hard cap
  `MAX_LEVERAGE`=5). `position_size_pct` is the margin; notional = margin x leverage.
- The scanner ranks every liquid crypto perpetual for both LONG and SHORT setups (shorts are scored by
  mirroring the price series, so both sides use identical rules). Stock/commodity perpetuals are skipped
  unless `SCAN_CRYPTO_ONLY=false`.
- The Bear can propose shorts, the Judge can answer `SHORT`; the RiskManager checks the stop is on the
  right side, within `MAX_STOP_LOSS_PCT`, R:R >= `MIN_REWARD_RISK`, and well inside the liquidation distance.
- Paper mode simulates taker fees, funding every 8h (00/08/16 UTC, live rates) and liquidation.
- **Risk-based sizing (default):** the Judge chooses leverage per trade (`MIN_LEVERAGE`-`MAX_LEVERAGE`, e.g. 10x-50x)
  and a risk budget; the position is sized so hitting the stop loses `RISK_PER_TRADE_PCT` of equity (fees
  included). Leverage is lowered automatically until liquidation is ~2x further than the stop, so higher
  leverage does not mean a bigger loss - it only uses less margin. All open stops together are capped by
  `MAX_TOTAL_RISK_PCT`.
- Quick scans every `SCAN_MINUTES` look for new opportunities between full council cycles.
- Optional Grok X sentiment (`XAI_API_KEY`); free social buzz is always on.
- Leverage multiplies losses as much as gains. Paper trade it first.

## Hard risk rules (the Judge cannot override these)

- Max 10% of equity per trade, one position at a time, long-only spot
- Judge confidence must be >= 0.65
- Stop loss mandatory, max 3% from entry; reward:risk >= 1.5
- Trading pauses for the day after a 3% realized loss, or after 4 trades
- Stops can only be moved up

All are configurable in `.env`.

## Files

- `agents.py` - the five agents and their prompts (edit prompts here)
- `market_data.py` - OHLCV, EMA/RSI/MACD/Bollinger/ATR, pattern detection
- `news.py` - free, keyless sources: 6 crypto RSS feeds + Google News (asset and macro), CoinGecko
  market cap/dominance/trending, mempool.space (BTC fees, hashrate), Fear & Greed, Binance futures
  funding/OI/long-short/top-trader/taker ratios
- `playbooks/bull.md`, `playbooks/bear.md` - pattern playbooks appended to the Bull and Bear prompts
  (edit these to change what each advocate looks for)
- `dashboard.py` + `dashboard.html` - local read-only dashboard: `python dashboard.py` then open
  http://127.0.0.1:8050 (every buy/sell with the Judge's reason, every meeting, open position, P&L)
- `test_offline.py` - offline self-test (no network, no keys): `python test_offline.py`
- `risk.py` - risk manager
- `executor.py` - paper and Binance order execution
- `llm.py` - AI providers (Gemini REST client, Anthropic SDK) behind one interface
- `scanner.py` - ranks all liquid pairs for long setups (pre-filter for the council)
- `main.py` - loop, trade lifecycle (stop/target/liquidation checks, futures funding every 8h)
- `state.json` - balances, open position, closed trades (created on first run)
- `decisions.jsonl` - full record of every meeting: all inputs and every agent's output

## Costs and limits

- Every meeting = 5 AI calls. The default `LOOP_MINUTES=240` is 30 calls/day. Gemini's free
  tier has small daily quotas that Google changes often; if a call is refused, that agent reports
  an error and a failed Judge means HOLD, so quota problems never cause a trade. Setting
  `ANALYST_MODEL` and `JUDGE_MODEL` to different models spreads calls over two quotas.
- Stop loss / take profit are enforced by the bot, not by orders on the exchange, so they only
  work while the bot is running. Keep it on a VPS, not a laptop that sleeps.
- Spot only, so the bot can't profit from falls; a bearish verdict means stay out or exit.
- LLM agents are not a proven edge. Most trading bots lose money once fees are included.
  This is not financial advice.
