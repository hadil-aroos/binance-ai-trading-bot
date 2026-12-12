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

## Backtest

```bash
python backtest.py                         # last 60 days, 20 most liquid pairs, your .env settings
python backtest.py --days 120 --pairs 30
python backtest.py --market futures --rr 2.5 --stop-atr 2
python backtest.py --symbols BTC/USDT,ETH/USDT,SOL/USDT
python backtest.py --market-filter          # with the BTC market-direction filter
python backtest.py --days 180 --sweep       # many settings, judged walk-forward on unseen data
python backtest.py --days 180 --compare     # every idea below alone vs the baseline, whole period + each half
python backtest.py --min-score 4 --market-filter --timeframe 4h   # combine settings
python backtest.py --timeframe 4h           # 4h candles (daily as the higher timeframe)
python backtest.py --breakeven-r 1 --trail-atr 2 --max-hold-hours 48 --partial-r 1
python backtest.py --maker-entry --bnb-discount 0.25 --range-mode --loss-streak 3 --max-correlated 1
python backtest.py --avg-adds 3 --avg-step-atr 1   # averaging down + exit at break-even (backtest only)
```

`--compare` runs each idea alone on the same candles: breakeven stop, partial profit, trailing stop, time stop,
losing-streak brake, correlation limit, maker entries + BNB discount, range mode, averaging down, and the best
sweep settings. Each is also run on the first and second half separately: an idea worth trusting helps in both.
The `worst` column is the single worst trade; averaging down typically shows a high win rate and a much
larger worst trade. The drawdown pause is off in `--compare` so every idea trades the whole period. `--maker-entry` assumes every limit entry fills (optimistic).

`--sweep` tries every combination of stop size, target, minimum scanner score and market filter. The best
combination on the whole period is shown but is in-sample (picked after seeing the results). The part that
counts is the walk-forward: the period is cut into segments, settings are picked on the earlier segments
only and then scored on the next, unseen one, and compared with your current settings on the same segments.

Replays real Binance candles (public data, no keys, cached in `backtest_data/`) through the bot's own
scanner and the real `RiskManager`, with fees and slippage. The AI agents are **not** replayed: each
decision is the scanner's top pick with a mechanical stop (`--stop-atr` x ATR) and target (`--rr` R after
fees). So it tests whether the scanner's picks plus the risk rules make money, not what the Judge would
do. Prints return, max drawdown, win rate, profit factor, fees, exits, best/worst pairs and which risk
rules refused trades, compared with buy-and-hold BTC; saves trades, equity curve and summary to
`backtest_results/`. Pairs are today's liquid ones (survivorship bias); past results do not predict
future ones.

### Entry rules vs random entries

```bash
python backtest.py --days 180 --entries                      # every entry rule against random entries
python backtest.py --days 180 --entries --until 2026-06-15   # the same on an earlier period
python backtest.py --entry breakout --trail-atr 3 --rr 10    # one rule, full report
```

`--entries` compares the scanner with three textbook rules (20-day breakout, 30-day relative strength, RSI(2)
dip in an uptrend) with two exits; in futures the mirror-image shorts are traded too (funding is not modelled). Each is measured against 200 runs of random entries that use
the same exit, fees and risk rules and trade about as often. An entry rule has an edge only if it beats random
entries in **several separate periods** (`--until`), not in one. These rules exist only in the backtest; the
live bot still uses its scanner (breakout can be paper traded, see below).

## Breakout strategy (paper only)

```bash
python main.py --strategy breakout                    # run it
python dashboard.py --strategy breakout --port 8051   # watch it
python report.py --strategy breakout                  # results
```

A mechanical rule, no AI calls: after every hourly candle it checks the 20 most liquid USDT perpetuals and buys the
first close above the 20-day high or shorts the first close below the 20-day low. Stop 1.5 ATR, then trailed 3 ATR
behind the best price. Every risk limit applies unchanged. It keeps its own balance and files
(`state-breakout.json`, ...), so it can paper trade next to the council bot.

Backtest, three separate periods (Dec 2024 - Dec 2026, before funding fees): +8.1%, +8.3%, +21.1%, better than 83%,
84% and 95% of random-entry runs, with drops of 17-29% from the peak (past the 15% drawdown pause, which was off).
The same rule lost money in two of three periods on 4h charts. That is weak evidence, hence paper only: the bot
refuses to run it on testnet or live.

## Performance report

```bash
python report.py                 # everything in state.json + decisions.jsonl
python report.py --mode live --days 30
```

Read-only. Closed trades by pair, side, exit reason, Judge confidence and debate winner (if higher
confidence does not win more often, the confidence means nothing). Then **does the council add value?**:
every meeting on a new scanner candidate is replayed with the backtest's mechanical stop/target on the
candles that really followed, and the candidates the Judge took are compared with the ones it skipped,
in R (multiples of the amount risked). Needs 10+ of each for a verdict. `--no-fetch` skips the downloads.

## Safety switches

- One copy at a time: `main.py` refuses to start while another copy uses the same `STATE_FILE` (two would
  overwrite each other's trades). Read-only commands, the dashboard, reports and backtests are not affected.
  Stop the running copy before using `--resume` or `--once`.
- `MAX_DRAWDOWN_PCT` (default 0.15): equity that far below its peak pauses new trades and sends an alert;
  open positions keep their stops and are still managed. Restart with `python main.py --resume`.
- `MARKET_FILTER` (default off): no new longs while BTC is in a daily downtrend, no shorts in an uptrend.
- `LOSS_STREAK_N` / `LOSS_STREAK_SIZE_MULT` (default off): after N losses in a row, new positions are smaller
  until the next win.
- `MAX_CORRELATED` / `CORRELATION_THRESHOLD` (default off): refuse a new position when N open same-side
  positions already move with it (30 days of hourly returns).

## Trade management (all off by default; test with `backtest.py --compare` first)

Checked by the exit watcher every CHECK_SECONDS. Stops only ever move in the trade's favour; live, the Binance
stop order is moved too. Positions that were scaled into (ADD) keep their stop unchanged.
- `BREAKEVEN_R`: once the trade is +N R, move the stop to entry + fees.
- `TRAIL_ATR`: trail the stop N x (entry-time ATR) behind the best price (moves in steps of 0.25 ATR).
- `MAX_HOLD_HOURS`: close positions older than this ("time stop").

## Council size

`COUNCIL=full` (default): Technical + News analysts, Bull + Bear, Judge, and the Judge's second look (up to 6 AI
calls per meeting). `COUNCIL=lean`: one Market Analyst call writes the technical, news, bull and bear reports,
then the Judge decides (2 calls, no second look). All risk rules apply the same way. Use `python report.py`
after a few weeks of each to see whether the bigger council's picks actually do better.

## Run it 24/7

The bot only runs while its computer is awake. To keep it running with the laptop closed, put it on a
small Linux server: see [deploy/VPS_GUIDE.md](deploy/VPS_GUIDE.md) (upload script, one-command setup,
systemd services that start on boot and restart on crashes, dashboard over an SSH tunnel).

## Going live

Before real money, follow [deploy/LIVE_CHECKLIST.md](deploy/LIVE_CHECKLIST.md): Telegram alerts, 1-2 weeks on
Binance Demo Trading, then a small live amount at low leverage. Live positions get real stop and target
orders on Binance (futures: two reduce-only trigger orders; spot: one OCO sell order), a fail-safe close if
those cannot be placed, and a startup check against the exchange.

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
- In paper mode stop loss / take profit are enforced by the bot only. In testnet/live they are also real
  orders on Binance, so they still fire if the bot is down; keep it on a VPS anyway so it can manage trades.
- Spot only, so the bot can't profit from falls; a bearish verdict means stay out or exit.
- LLM agents are not a proven edge. Most trading bots lose money once fees are included.
  This is not financial advice.
