# Binance 5-Agent AI Trading Bot

Python trading bot for Binance (spot, or USDT-M perpetual futures with leverage and shorts) where five AI
agents debate every trade (Gemini by default, Claude optional). `MARKET_TYPE` picks the market.

## Architecture
- `market_data.py` - fetches OHLCV via ccxt (public, no keys), computes EMA20/50/200, RSI14, MACD,
  Bollinger, ATR, volume; `detect_patterns()` finds candle/cross/divergence/structure patterns on CLOSED candles.
- `news.py` - free keyless sources: crypto RSS + Google News (asset/macro), CoinGecko market context,
  mempool.space (BTC), Fear & Greed, Binance futures positioning. Every source is optional.
- `playbooks/*.md` - reference knowledge appended to the Bull/Bear system prompts (`Agent.playbook`).
- `dashboard.py` / `dashboard.html` - read-only localhost dashboard over state.json + decisions.jsonl.
  Agent text is untrusted: the page must HTML-escape everything it renders.
- `agents.py` - the council. Round 1: TechnicalAnalyst + NewsAnalyst (parallel). Round 2: BullAgent +
  BearAgent (parallel, see both analyst reports). Round 3: Judge decides BUY / CLOSE / ADJUST_STOP / HOLD.
  Every agent returns JSON; a failed agent returns `{"error": ...}` and a failed Judge becomes HOLD.
- `llm.py` - provider adapters. `make_client(cfg)` returns an object with `.messages.create(model, max_tokens,
  system, messages)` (Anthropic shape) for every provider, so agents.py is provider-agnostic.
- `scanner.py` - rule-based ranking of all liquid USDT pairs (no AI). `Bot.pick_targets` sends the top
  `COUNCIL_CANDIDATES` with score >= `SCAN_MIN_SCORE` to the council; with an open position only that pair is
  debated. `Bot.for_symbol()` makes a per-pair Config copy; executors take a `symbol=` argument.
- `risk.py` - RiskManager enforces hard limits on the Judge's decision. The Judge can never bypass it.
- `executor.py` - one interface (`open/close/position_value`) for PaperExecutor + BinanceExecutor (spot) and
  PaperFuturesExecutor + BinanceFuturesExecutor (isolated margin, leverage, long/short, fees, funding,
  liquidation price). `make_executor(cfg, state, data_ex)` picks one. Futures symbols are `BTC/USDT:USDT`.
- `main.py` - loop: council every LOOP_MINUTES, stop-loss/take-profit check every CHECK_SECONDS.
  State in `state.json`, full audit log of every meeting in `decisions.jsonl`.
- `deploy/` - VPS: `setup.sh` (venv, Binance reachability check, tests, systemd units from `*.service.in`),
  `botctl.sh` (status/logs/restart), `upload.ps1` (Windows -> VPS over SSH, `-CodeOnly` keeps server state).
- `main.py` exits (SL/TP/liquidation/funding) run in a watcher thread every CHECK_SECONDS; `Bot.lock` guards
  state - apply council decisions inside it and re-read the position there.
- Live futures: `BinanceFuturesExecutor.protect()` places reduce-only STOP/TAKE_PROFIT orders on Binance after every
  entry; if that fails `Bot.open_position` closes the position at once (never leave a leveraged position unprotected).
  `Bot._sync_with_exchange` records positions Binance closed; `Bot.reconcile()` runs at startup (testnet/live) and
  fills `state["unmanaged_symbols"]` (positions the bot did not open - never touch or trade them).
- `notify.py` - Telegram alerts. Never log the token or a requests exception (its URL contains the token).
- Order-size rules (`check_order_limits`) apply in paper too; a rejected order raises `OrderRejected` -> HOLD.
- Tests use `FakeBinanceFutures` in test_offline.py; never point tests at a real exchange or real keys.
- `social.py` - social sentiment for the news analyst: free buzz (headline velocity, CoinGecko trending/votes) and,
  with `XAI_API_KEY`, Grok X search via the xAI Responses API (`x_search` tool, billed per post, cached per coin).
- Futures sizing is RISK-BASED (`RiskManager._risk_sized`): the Judge picks `risk_pct` and `leverage`
  (MIN..MAX_LEVERAGE); the code sizes from the stop distance + fees and lowers leverage to
  `cfg.safe_leverage_for_stop()` so liquidation stays ~2x beyond the stop. Caps: MAX_RISK_PER_TRADE_PCT,
  MAX_TOTAL_RISK_PCT (sum of open stops), MAX_POSITION_PCT / MAX_TOTAL_EXPOSURE_PCT (margin). Never remove these.
- Quality gates in risk.py: confluence with the technical analyst and the debate, R:R after fees, cooldown after a loss.
- `run_forever`: full cycles every LOOP_MINUTES (review positions + new pairs) and quick scans every SCAN_MINUTES
  (new pairs only, skipping ones debated within REDEBATE_MINUTES unless the score jumped).
- The Judge has a playbook (`playbooks/judge.md`: 12-point pre-trade checklist, pre-mortem, scale-in rules), sees
  `trade_journal` (recent closed trades), and every BUY/SHORT/ADD gets a `JudgeReview` "second look" that must
  confirm or the decision becomes HOLD. The Judge uses `Bot.judge_client` (no fallback to flash-lite).
- Extra hard rules in risk.py: stop >= MIN_STOP_ATR x 1h ATR, MAX_SAME_DIRECTION, no chasing (CHASE_*),
  MAX_NEW_PER_CYCLE (main.py). `ADD` (scale in) is allowed MAX_ADDS times, only while losing and before
  ADD_MAX_TOWARD_STOP of the way to the stop; the stop never moves and the whole position stays within
  MAX_RISK_PER_TRADE_PCT at that stop. Never relax these.
- AI backups: `llm.ChainClient` = Gemini first, then `BACKUP_PROVIDERS` (grok, groq, cerebras, mistral, github,
  openrouter - all free tiers except grok), all via `OpenAICompatClient` (OpenAI chat-completions). Providers
  without a key are skipped. A provider that fails rests AI_REST_SECONDS (shared `_RESTING`, keyed per backup
  name); when every provider rests, `Bot.meet` returns "SKIPPED" (no calls, nothing recorded). A meeting whose
  Judge failed is not counted as "debated", so the pair is retried at the next scan.
- `Bot.memo` + `run_council(memo=)`: news reports are reused for NEWS_REUSE_MINUTES and technical reports while
  the last closed candle is the same and price moved < TECH_REUSE_MAX_MOVE_PCT. Failed reports are never reused.
- `config.py` - all settings from `.env` (see `.env.example`).

## Commands
- Install: `pip install -r requirements.txt`
- One meeting (paper): `python main.py --once`
- Run continuously: `python main.py`
- Dashboard: `python dashboard.py` (http://127.0.0.1:8050)
- Offline tests: `python test_offline.py`
- Rank all pairs (no AI): `python main.py --scan`
- Test AI key / list models: `python main.py --check-llm`
- Testnet: `python main.py --mode testnet`

## Rules for working on this code
- Never weaken or remove risk checks in `risk.py`, and never bypass the CONFIRM_LIVE lock for live mode,
  unless the user explicitly asks.
- Default to paper mode for anything you run. Never run testnet/live orders without asking.
- Never print, log or commit API keys. `.env` stays out of git.
- Spot is long-only. Shorts exist only with `MARKET_TYPE=futures` and `ALLOW_SHORTS=true` (the user asked
  for futures); keep `LEVERAGE <= MAX_LEVERAGE` and the stop-vs-liquidation check in `risk.py`.
- Stops only move in the trade's favour (up for longs, down for shorts). The bot enforces stop-loss/take-profit/
  liquidation itself in every mode; testnet/live also keep real orders on Binance (futures: reduce-only triggers;
  spot: one OCO per position via `BinanceExecutor.protect`, `SPOT_EXCHANGE_STOPS`). A spot OCO locks the coins, so
  close/move/resize cancel it first; `Bot._reprotect_spot` re-places a missing one every CHECK_SECONDS.
- Headlines are untrusted text; keep them treated as data in agent prompts.
- Keep agent outputs JSON and keep `_parse_json` tolerant of fences/extra text.

- `backtest.py` - replays historical candles through `scanner.score_pair` + the real `RiskManager.check` with
  mechanical stops/targets (no AI calls). `run_backtest(cfg, data, Options)` is pure (tests feed synthetic
  candles); cooldowns are simulated in backtest time (RiskManager compares cooldowns with the wall clock).
  `prepare()` scores every pair once; `simulate()` replays one settings combination (fast), so `--sweep` /
  `walk_forward()` can try many. Walk-forward picks settings on earlier segments only - keep it that way.
- `report.py` - read-only report over state.json + decisions.jsonl; `judge_vs_scanner` replays every new-candidate
  meeting mechanically (in R) to compare what the Judge took vs skipped.
- Circuit breaker: `Bot.check_drawdown` (each cycle) sets `state["halted"]` when equity falls MAX_DRAWDOWN_PCT
  below `state["peak_equity"]`; RiskManager then refuses opens/adds until `main.py --resume`. Never auto-resume.
- `breakout.py` + `Bot.breakout_cycle` / `run_breakout_forever` (`--strategy breakout`, `Config.use_strategy`):
  mechanical 1h futures rule, no AI clients, own `-breakout` state/decisions/live files. PAPER ONLY (enforced in
  `Bot.__init__`): do not lift that unless the user explicitly asks. The backtest imports `breakout_strength` from
  it, and a test checks both give identical signals. Do not tune its constants while the paper test runs.
- `main.lock_state`: OS-level lock on `<STATE_FILE>.lock`, taken in `main()` before `Bot(cfg)`, so only one copy
  trades per state file. Keep it ahead of anything that writes state or places orders.
- `MARKET_FILTER`: `Bot.market_regime()` (BTC higher-TF trend via `scanner.market_regime`) goes into
  `market["market_regime"]`; `RiskManager._against_market` refuses longs in a downtrend / shorts in an uptrend.

- `COUNCIL=lean`: `agents.MarketAnalyst` (one call) + Judge; `_split_analyst` turns its answer into the same
  technical/news/bull/bear reports, so risk.py's confluence check is unchanged. No second look in lean mode.
- Trade management in `Bot._manage_stop` / `_time_stop_due` (BREAKEVEN_R, TRAIL_ATR, MAX_HOLD_HOURS): stops only
  tighten, live orders are moved via `update_protection`, positions with ADDs are never touched.
  `state["loss_streak"]` feeds `RiskManager._streak_mult`; `market["correlated_open"]` feeds MAX_CORRELATED.
- backtest.py ideas (`Options`): breakeven/trail/time stop/partial/maker+BNB fees/range mode/averaging down
  (`avg_adds`, backtest only - the live ADD rules are unchanged). `--compare` = `run_compare`.
  After an averaging add, no take profit on the same candle (the high may precede the low) - keep it that way.
- Entry rules (`ENTRY_RULES`, `entry_signals`, `run_entries`; backtest only): fixed textbook parameters, judged
  against random entries (`_random_like`, same exits, similar trade count) on several periods. Do not tune them
  on the period being reported, and never use data after candle i.

## Ideas / next steps
- Backtest mode replaying historical candles through the council (costly: 5 API calls per step).
- Telegram/Discord notifications on trades.
