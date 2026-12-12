"""Configuration loaded from environment variables (or a .env file)."""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


# (analyst model, judge model) used when ANALYST_MODEL / JUDGE_MODEL are left empty
_DEFAULT_MODELS = {
    "gemini": ("gemini-flash-latest", "gemini-flash-latest"),
    "anthropic": ("claude-sonnet-5-5", "claude-opus-5-5"),
}
_DEFAULT_MODELS.setdefault(_env("LLM_PROVIDER", "gemini").lower(), ("", ""))


@dataclass
class Config:
    # --- trading ---
    mode: str = _env("MODE", "paper").lower()          # paper | testnet | live
    market_type: str = _env("MARKET_TYPE", "spot").lower()  # spot | futures (Binance USDT-M perpetuals)
    symbol: str = _env("SYMBOL", "BTC/USDT")           # used when SCAN_ALL=false
    # --- multi-pair scanner ---
    scan_all: bool = _env("SCAN_ALL", "true").lower() in ("1", "true", "yes")
    scan_quote: str = _env("SCAN_QUOTE", "USDT")                        # all pairs quoted in this asset
    scan_crypto_only: bool = _env("SCAN_CRYPTO_ONLY", "true").lower() in ("1", "true", "yes")  # futures: skip stocks/gold/oil
    scan_min_volume: float = float(_env("SCAN_MIN_VOLUME", "10000000"))  # min 24h volume in quote asset
    scan_top_n: int = int(_env("SCAN_TOP_N", "80"))                     # most liquid pairs to score
    council_candidates: int = int(_env("COUNCIL_CANDIDATES", "1"))      # top pairs the council debates
    scan_min_score: float = float(_env("SCAN_MIN_SCORE", "2.0"))        # below this, skip the council
    # opportunity scans between full council cycles (scanning is free; only new candidates cost AI calls)
    scan_minutes: int = int(_env("SCAN_MINUTES", "0"))                  # 0 = only scan at full cycles
    scan_candidates: int = int(_env("SCAN_CANDIDATES", "2"))            # max pairs debated per quick scan
    redebate_minutes: int = int(_env("REDEBATE_MINUTES", "120"))        # don't re-debate a pair sooner...
    redebate_score_jump: float = float(_env("REDEBATE_SCORE_JUMP", "1.5"))  # ...unless its score jumped this much
    # trade quality
    require_confluence: bool = _env("REQUIRE_CONFLUENCE", "true").lower() in ("1", "true", "yes")
    min_stop_atr: float = float(_env("MIN_STOP_ATR", "1.5"))              # stop at least this many 1h ATRs away
    max_same_direction: int = int(_env("MAX_SAME_DIRECTION", "2"))        # open longs (or shorts) at once
    max_new_per_cycle: int = int(_env("MAX_NEW_PER_CYCLE", "2"))          # new positions per council cycle
    chase_max_24h_pct: float = float(_env("CHASE_MAX_24H_PCT", "8"))      # no short after a bigger 24h drop...
    chase_rsi: float = float(_env("CHASE_RSI", "40"))                    # ...with RSI below this (mirror for longs)
    judge_second_look: bool = _env("JUDGE_SECOND_LOOK", "true").lower() in ("1", "true", "yes")
    # scale in: add ONCE to a losing position, stop unchanged, whole position within one trade's risk budget
    max_adds: int = int(_env("MAX_ADDS", "1"))
    add_max_toward_stop: float = float(_env("ADD_MAX_TOWARD_STOP", "0.6"))  # not once price is >60% of the way to the stop
    cooldown_hours: float = float(_env("COOLDOWN_HOURS", "6"))          # no re-entry on a pair after a loss
    timeframe: str = _env("TIMEFRAME", "1h")           # main analysis timeframe
    higher_timeframe: str = _env("HIGHER_TIMEFRAME", "1d")
    loop_minutes: int = int(_env("LOOP_MINUTES", "60"))   # how often the council meets
    check_seconds: int = int(_env("CHECK_SECONDS", "30"))  # stop-loss / take-profit polling

    # --- keys ---
    binance_api_key: str = _env("BINANCE_API_KEY", "")
    binance_api_secret: str = _env("BINANCE_API_SECRET", "")
    anthropic_api_key: str = _env("ANTHROPIC_API_KEY", "")
    gemini_api_key: str = _env("GEMINI_API_KEY", "")

    # --- AI provider + models ---
    llm_provider: str = _env("LLM_PROVIDER", "gemini").lower()   # gemini | anthropic
    analyst_model: str = _env("ANALYST_MODEL", "") or _DEFAULT_MODELS[_env("LLM_PROVIDER", "gemini").lower()][0]
    judge_model: str = _env("JUDGE_MODEL", "") or _DEFAULT_MODELS[_env("LLM_PROVIDER", "gemini").lower()][1]
    # tried in order when the main model is overloaded, out of quota, too slow or retired (Gemini only)
    fallback_models: tuple = tuple(m.strip() for m in _env(
        "FALLBACK_MODELS", "gemini-3.5-flash,gemini-flash-lite-latest").split(",") if m.strip())
    # the Judge never falls back to the weakest model: if these are all unavailable it simply HOLDs
    judge_fallback_models: tuple = tuple(m.strip() for m in _env(
        "JUDGE_FALLBACK_MODELS", "gemini-3.5-flash,gemini-flash-latest").split(",") if m.strip())

    # --- risk limits (enforced in code, the Judge cannot override them) ---
    paper_start_balance: float = float(_env("PAPER_START_BALANCE", "1000"))
    fee_rate: float = float(_env("FEE_RATE", "0.001"))
    max_position_pct: float = float(_env("MAX_POSITION_PCT", "0.10"))      # of equity per trade
    min_confidence: float = float(_env("MIN_CONFIDENCE", "0.65"))
    max_stop_loss_pct: float = float(_env("MAX_STOP_LOSS_PCT", "0.03"))    # max distance entry -> stop
    min_reward_risk: float = float(_env("MIN_REWARD_RISK", "1.5"))
    # spot testnet/live: keep a real OCO (stop + target) sell order on Binance so exits survive the bot going down
    spot_exchange_stops: bool = _env("SPOT_EXCHANGE_STOPS", "true").lower() in ("1", "true", "yes")
    # only used when a pair does not allow market stop orders: the stop becomes a limit sell this far below it
    spot_stop_limit_slippage: float = float(_env("SPOT_STOP_LIMIT_SLIPPAGE", "0.005"))
    daily_loss_limit_pct: float = float(_env("DAILY_LOSS_LIMIT_PCT", "0.03"))
    # circuit breaker: equity this far below its peak pauses NEW trades until `python main.py --resume`
    # (open positions keep their stops and are still managed). 0 = off.
    max_drawdown_pct: float = float(_env("MAX_DRAWDOWN_PCT", "0.15"))
    # market-direction filter: no new longs while MARKET_FILTER_SYMBOL is in a downtrend on HIGHER_TIMEFRAME
    # (price < EMA50 < EMA200), no new shorts while it is in an uptrend
    market_filter: bool = _env("MARKET_FILTER", "false").lower() in ("1", "true", "yes")
    market_filter_symbol: str = _env("MARKET_FILTER_SYMBOL", "BTC/USDT")
    # COUNCIL=lean: one analyst call + the Judge (2 AI calls) instead of 4 agents + Judge + second look
    council_mode: str = _env("COUNCIL", "full").lower()
    # --- trade management (enforced by the exit watcher; all 0 = off) ---
    breakeven_r: float = float(_env("BREAKEVEN_R", "0"))         # move the stop to entry+fees once +N R
    trail_atr: float = float(_env("TRAIL_ATR", "0"))             # trail the stop N x the entry ATR behind the best price
    max_hold_hours: float = float(_env("MAX_HOLD_HOURS", "0"))   # close trades older than this ("time stop")
    # losing-streak brake: after N losses in a row, new positions use this fraction of the normal size
    loss_streak_n: int = int(_env("LOSS_STREAK_N", "0"))
    loss_streak_size_mult: float = float(_env("LOSS_STREAK_SIZE_MULT", "0.5"))
    # correlation limit: at most N open positions (same side) whose hourly returns correlate above the threshold
    max_correlated: int = int(_env("MAX_CORRELATED", "0"))
    correlation_threshold: float = float(_env("CORRELATION_THRESHOLD", "0.7"))
    max_trades_per_day: int = int(_env("MAX_TRADES_PER_DAY", "4"))
    max_open_positions: int = int(_env("MAX_OPEN_POSITIONS", "3"))                 # different pairs at once
    max_total_exposure_pct: float = float(_env("MAX_TOTAL_EXPOSURE_PCT", "0.30"))  # all positions together

    # --- futures only (MARKET_TYPE=futures) ---
    leverage: int = int(_env("LEVERAGE", "3"))                    # default when the Judge does not pick one
    min_leverage: int = int(_env("MIN_LEVERAGE", "1"))            # the Judge picks leverage per trade within
    max_leverage: int = int(_env("MAX_LEVERAGE", "5"))            # MIN..MAX; risk.py lowers it to a safe value
    # risk-based sizing: the $ loss if the stop is hit is a fixed % of equity, whatever the leverage
    risk_based_sizing: bool = _env("RISK_BASED_SIZING", "true").lower() in ("1", "true", "yes")
    risk_per_trade_pct: float = float(_env("RISK_PER_TRADE_PCT", "0.01"))          # default risk per trade
    max_risk_per_trade_pct: float = float(_env("MAX_RISK_PER_TRADE_PCT", "0.015"))  # Judge may go up to this
    max_total_risk_pct: float = float(_env("MAX_TOTAL_RISK_PCT", "0.06"))          # all open stops together
    allow_shorts: bool = _env("ALLOW_SHORTS", "true").lower() in ("1", "true", "yes")
    futures_fee_rate: float = float(_env("FUTURES_FEE_RATE", "0.0005"))      # taker fee per side
    maintenance_margin_rate: float = float(_env("MAINTENANCE_MARGIN_RATE", "0.005"))

    # --- social sentiment (optional Grok / free buzz) ---
    xai_api_key: str = _env("XAI_API_KEY", "")
    xai_model: str = _env("XAI_MODEL", "grok-4.7")
    xai_max_turns: int = int(_env("XAI_MAX_TURNS", "2"))           # caps X posts fetched (= cost) per call
    # --- backup AI providers when Gemini is out of quota / down (same key also powers Grok X sentiment) ---
    backup_providers: tuple = tuple(x.strip().lower() for x in _env(
        "BACKUP_PROVIDERS", "grok,groq,cerebras,mistral,github,openrouter").split(",") if x.strip())
    xai_chat_model: str = _env("XAI_CHAT_MODEL", "grok-4.7")
    groq_api_key: str = _env("GROQ_API_KEY", "")
    groq_model: str = _env("GROQ_MODEL", "openai/gpt-oss-120b,openai/gpt-oss-20b")
    cerebras_api_key: str = _env("CEREBRAS_API_KEY", "")
    cerebras_model: str = _env("CEREBRAS_MODEL", "gpt-oss-120b,llama-3.3-70b,qwen-3-32b")
    mistral_api_key: str = _env("MISTRAL_API_KEY", "")
    mistral_model: str = _env("MISTRAL_MODEL", "mistral-small-latest,mistral-medium-latest")
    github_models_token: str = _env("GITHUB_MODELS_TOKEN", "")
    github_model: str = _env("GITHUB_MODEL", "openai/gpt-4.1-mini,openai/gpt-4.1")
    openrouter_api_key: str = _env("OPENROUTER_API_KEY", "")
    openrouter_model: str = _env("OPENROUTER_MODEL",
                                 "nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3.5-super-vl:free,"
                                 "dots-studio/dots-3-note-preview:free,google/gemma-4-31b-it:free")
    # a provider that failed (quota, rate limit, outage) is skipped for this long (or its "retry after")
    ai_rest_seconds: int = int(_env("AI_REST_SECONDS", "180"))
    # reuse AI reports that barely change between meetings on the same pair (saves free quota)
    news_reuse_minutes: int = int(_env("NEWS_REUSE_MINUTES", "60"))       # 0 = never reuse
    tech_reuse_minutes: int = int(_env("TECH_REUSE_MINUTES", "60"))       # ...only while no new candle closed
    tech_reuse_max_move_pct: float = float(_env("TECH_REUSE_MAX_MOVE_PCT", "0.5"))  # ...and price moved less
    social_cache_minutes: int = int(_env("SOCIAL_CACHE_MINUTES", "30"))

    # --- notifications (optional) ---
    telegram_bot_token: str = _env("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = _env("TELEGRAM_CHAT_ID", "")

    # --- live safety switch ---
    confirm_live: str = _env("CONFIRM_LIVE", "")

    # --- files ---
    state_file: str = _env("STATE_FILE", "state.json")
    decisions_file: str = _env("DECISIONS_FILE", "decisions.jsonl")
    # council = scanner + AI agents; breakout = the mechanical rule in breakout.py (paper only)
    strategy: str = _env("STRATEGY", "council").lower()

    def use_strategy(self, name=None):
        """Pick the strategy. Breakout keeps its own files (state-breakout.json, ...), so its balance and trades
        never mix with the council's and both can paper trade at the same time."""
        self.strategy = (name or self.strategy).lower()
        if self.strategy not in ("council", "breakout"):
            raise SystemExit("STRATEGY must be council or breakout")
        if self.strategy == "breakout":
            for field in ("state_file", "decisions_file"):
                root, ext = os.path.splitext(getattr(self, field))
                if not root.endswith("-breakout"):
                    setattr(self, field, f"{root}-breakout{ext}")
        return self

    @property
    def live_file(self) -> str:
        name = "live-breakout.json" if self.strategy == "breakout" else "live.json"
        return os.path.join(os.path.dirname(os.path.abspath(self.state_file)), name)

    @property
    def base_asset(self) -> str:
        return self.symbol.split("/")[0]

    @property
    def quote_asset(self) -> str:
        return self.symbol.split("/")[1].split(":")[0]   # futures symbols look like BTC/USDT:USDT

    @property
    def raw_symbol(self) -> str:
        return self.base_asset + self.quote_asset

    @property
    def is_futures(self) -> bool:
        return self.market_type == "futures"

    def symbol_for(self, base_quote: str) -> str:
        """'BTC/USDT' -> 'BTC/USDT:USDT' in futures mode (ccxt's name for the USDT-M perpetual)."""
        if self.is_futures and ":" not in base_quote:
            return f"{base_quote}:{base_quote.split('/')[1]}"
        return base_quote

    @property
    def trade_fee_rate(self) -> float:
        return self.futures_fee_rate if self.is_futures else self.fee_rate

    def liquidation_distance(self) -> float:
        """Approximate adverse move (fraction of entry) that liquidates an isolated position."""
        return max(1.0 / max(self.leverage, 1) - self.maintenance_margin_rate, 0.0)

    def liquidation_distance_at(self, leverage) -> float:
        return max(1.0 / max(leverage, 1) - self.maintenance_margin_rate, 0.0)

    def safe_leverage_for_stop(self, stop_dist: float) -> int:
        """Highest leverage whose liquidation is at least ~2x further away than the stop."""
        need = stop_dist / 0.49 + self.maintenance_margin_rate
        return max(int(1.0 / need), 1) if need > 0 else self.max_leverage

    @property
    def effective_max_stop_pct(self) -> float:
        """Widest stop the RiskManager will accept: MAX_STOP_LOSS_PCT, and in futures also under half
        the liquidation distance (at 20x liquidation is ~4.5% away, so stops must be < ~2.25%)."""
        if self.is_futures:
            lev = self.min_leverage if self.risk_based_sizing else self.leverage
            return min(self.max_stop_loss_pct, 0.5 * self.liquidation_distance_at(lev) * 0.98)
        return self.max_stop_loss_pct

    def risk_rules(self) -> dict:
        if self.is_futures:
            side_txt = "LONG and SHORT allowed." if self.allow_shorts else "LONG only."
            if self.risk_based_sizing:
                market = (f"Binance USDT-M perpetual FUTURES, isolated margin, leverage chosen per trade "
                          f"{self.min_leverage}x-{self.max_leverage}x. {side_txt}")
                extra = {"leverage_range": [self.min_leverage, self.max_leverage],
                         "default_leverage": self.leverage,
                         "sizing": ("RISK-BASED: you choose risk_pct (fraction of equity lost if the stop is hit, "
                                    f"{0.0025}-{self.max_risk_per_trade_pct}); the code sizes the position from your "
                                    "stop distance. Leverage only changes margin used, not the $ at risk."),
                         "default_risk_pct": self.risk_per_trade_pct,
                         "max_total_open_risk_pct": self.max_total_risk_pct,
                         "leverage_safety": ("leverage is lowered automatically so liquidation is >= ~2x further "
                                             "than the stop: tight stops allow high leverage, wide stops force low"),
                         "liquidation_distance_by_leverage": {f"{x}x": round(self.liquidation_distance_at(x), 4)
                                                              for x in (10, 20, 30, 50)},
                         "funding": "paid/received every 8h on the notional (longs pay when funding > 0)"}
            else:
                market = f"Binance USDT-M perpetual FUTURES, isolated margin, {self.leverage}x leverage. {side_txt}"
                extra = {"leverage": self.leverage,
                         "approx_liquidation_distance_pct": round(self.liquidation_distance(), 4),
                         "position_size_means": "MARGIN as a fraction of equity; notional = margin x leverage",
                         "funding": "paid/received every 8h on the notional (longs pay when funding > 0)"}
        else:
            market, extra = "Binance SPOT, long-only (bearish view = stay flat or close)", {}
        return {
            "market": market, **extra,
            "max_position_pct_of_equity": self.max_position_pct,
            "max_open_positions": self.max_open_positions,
            "max_total_exposure_pct_of_equity": self.max_total_exposure_pct,
            "min_confidence_to_trade": self.min_confidence,
            "max_stop_loss_distance_pct": round(self.effective_max_stop_pct, 4),
            "min_reward_to_risk": self.min_reward_risk,
            "min_stop_distance_in_1h_atr": self.min_stop_atr,
            "max_positions_same_direction": self.max_same_direction,
            "max_new_positions_per_cycle": self.max_new_per_cycle,
            "scale_in": (f"ADD allowed {self.max_adds}x per position, only while it is losing and price is less than "
                         f"{self.add_max_toward_stop:.0%} of the way to the stop; the stop never moves and the whole "
                         "position must stay within one trade's risk budget"),
            "no_chasing": (f"no short after a 24h drop beyond -{self.chase_max_24h_pct}% with 1h RSI < {self.chase_rsi}; "
                           f"no long after a 24h rise beyond +{self.chase_max_24h_pct}% with 1h RSI > {100 - self.chase_rsi}"),
            "daily_loss_limit_pct": self.daily_loss_limit_pct,
            "max_drawdown_from_peak_pct": self.max_drawdown_pct or None,
            **({"loss_streak_brake": f"after {self.loss_streak_n} losses in a row new positions are sized "
                                     f"x{self.loss_streak_size_mult}"} if self.loss_streak_n > 0 else {}),
            **({"correlation_limit": f"at most {self.max_correlated} open same-side positions with hourly return "
                                     f"correlation above {self.correlation_threshold}"} if self.max_correlated > 0 else {}),
            **({"automatic_trade_management": {k: v for k, v in (
                ("stop_to_breakeven_at_R", self.breakeven_r), ("trailing_stop_atr", self.trail_atr),
                ("time_stop_hours", self.max_hold_hours)) if v}}
               if (self.breakeven_r or self.trail_atr or self.max_hold_hours) else {}),
            **({"market_filter": (f"no new longs while {self.market_filter_symbol} is in a {self.higher_timeframe} "
                                  "downtrend, no new shorts while it is in an uptrend")} if self.market_filter else {}),
            "max_trades_per_day": self.max_trades_per_day,
            "fee_rate_per_side": self.trade_fee_rate,
        }
