"""Hard risk limits. The Judge proposes, the RiskManager disposes."""
from datetime import datetime, timezone

OPEN_LONG = ("BUY", "LONG", "OPEN_LONG")
OPEN_SHORT = ("SHORT", "SELL_SHORT", "OPEN_SHORT")


MIN_RISK = 0.0025  # smallest risk budget worth a trade (0.25% of equity)


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_risk_pct(positions, equity, fee_rate=0.0):
    """Fraction of equity lost if every open position hit its stop (stops in profit count as 0)."""
    total = 0.0
    for p in positions:
        entry, stop, qty = p.get("entry_price"), p.get("stop_loss"), p.get("qty") or 0
        if not entry or not stop:
            continue
        adverse = (stop - entry) if p.get("side") == "short" else (entry - stop)
        total += max(adverse, 0) * qty + 2 * fee_rate * entry * qty
    return total / max(equity, 1e-9)


def return_correlation(closes_a, closes_b):
    """Correlation of two price series' period returns (aligned on their last common points), or None."""
    import numpy as np
    n = min(len(closes_a), len(closes_b))
    if n < 30:
        return None
    a = np.diff(np.log(np.asarray(closes_a[-n:], dtype=float)))
    b = np.diff(np.log(np.asarray(closes_b[-n:], dtype=float)))
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class RiskManager:
    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def _hold(reason):
        return {"action": "HOLD"}, reason

    def check(self, decision: dict, price: float, state: dict, equity: float, symbol=None, council=None,
              market=None):
        cfg = self.cfg
        action = str(decision.get("action", "HOLD")).upper().replace(" ", "_")
        positions = state.get("positions") or []
        symbol = symbol or cfg.symbol
        pos = next((p for p in positions if p.get("symbol") == symbol), None)
        pos_side = (pos or {}).get("side", "long")
        daily = state["daily"]

        if action in OPEN_LONG or action in OPEN_SHORT:
            side = "short" if action in OPEN_SHORT else "long"
            verb = "SHORT" if side == "short" else "BUY"
            if side == "short" and not (cfg.is_futures and cfg.allow_shorts):
                return self._hold("SHORT rejected: shorting needs MARKET_TYPE=futures and ALLOW_SHORTS=true")
            if cfg.is_futures and not 1 <= cfg.min_leverage <= cfg.leverage <= cfg.max_leverage:
                return self._hold(f"{verb} rejected: leverage settings invalid "
                                  f"(MIN {cfg.min_leverage} <= LEVERAGE {cfg.leverage} <= MAX {cfg.max_leverage})")
            if pos:
                return self._hold(f"{verb} rejected: already holding {symbol}")
            if symbol in (state.get("unmanaged_symbols") or []):
                return self._hold(f"{verb} rejected: {symbol} has a position on Binance the bot did not open")
            until = (state.get("cooldowns") or {}).get(symbol)
            if until and until > _now_iso():
                return self._hold(f"{verb} rejected: {symbol} is cooling down after a loss until {until[11:16]} UTC")
            if len(positions) >= cfg.max_open_positions:
                return self._hold(f"{verb} rejected: {len(positions)} positions open (max {cfg.max_open_positions})")
            same = sum(1 for p in positions if p.get("side", "long") == side)
            if same >= cfg.max_same_direction:
                return self._hold(f"{verb} rejected: already {same} {side}s open (max {cfg.max_same_direction} "
                                  "in one direction, they move together)")
            if daily["trades"] >= cfg.max_trades_per_day:
                return self._hold(f"{verb} rejected: max trades per day reached")
            if daily["realized_pnl"] <= -cfg.daily_loss_limit_pct * max(daily.get("start_equity") or equity, 1e-9):
                return self._hold(f"{verb} rejected: daily loss limit hit, trading paused until tomorrow (UTC)")
            halted = state.get("halted")
            if halted:
                return self._hold(f"{verb} rejected: trading paused after a {halted.get('drawdown_pct', '?')}% drawdown "
                                  "from the peak (restart with: python main.py --resume)")
            why = self._against_market(side, market)
            if why:
                return self._hold(f"{verb} rejected: {why}")
            corr = (market or {}).get("correlated_open")
            if cfg.max_correlated > 0 and corr is not None and corr >= cfg.max_correlated:
                return self._hold(f"{verb} rejected: already {corr} open {side}(s) moving with this pair "
                                  f"(correlation > {cfg.correlation_threshold}, max {cfg.max_correlated})")

            conf = _num(decision.get("confidence")) or 0
            if conf < cfg.min_confidence:
                return self._hold(f"{verb} rejected: confidence {conf:.2f} < {cfg.min_confidence}")
            if cfg.require_confluence and council is not None:
                why = self._confluence_problem(side, council)
                if why:
                    return self._hold(f"{verb} rejected: no confluence - {why}")

            sl, tp = _num(decision.get("stop_loss")), _num(decision.get("take_profit"))
            if side == "long":
                if not sl or sl >= price:
                    return self._hold("BUY rejected: stop loss missing or not below price")
                if not tp or tp <= price:
                    return self._hold("BUY rejected: take profit missing or not above price")
            else:
                if not sl or sl <= price:
                    return self._hold("SHORT rejected: stop loss missing or not above price")
                if not tp or tp >= price:
                    return self._hold("SHORT rejected: take profit missing or not below price")

            stop_dist = abs(price - sl) / price
            if stop_dist > cfg.max_stop_loss_pct:
                return self._hold(f"{verb} rejected: stop {stop_dist:.2%} away > max {cfg.max_stop_loss_pct:.2%}")
            why = self._noise_or_chase(side, stop_dist, market)
            if why:
                return self._hold(f"{verb} rejected: {why}")
            # reward:risk AFTER fees (entry + exit), so fee-eaten setups are refused
            fees = 2 * cfg.trade_fee_rate
            rr = (abs(tp - price) / price - fees) / (stop_dist + fees)
            if rr < cfg.min_reward_risk:
                return self._hold(f"{verb} rejected: reward:risk after fees {rr:.2f} < {cfg.min_reward_risk}")

            exposure = sum(p.get("cost") or 0 for p in positions) / max(equity, 1e-9)
            room = cfg.max_total_exposure_pct - exposure
            if room <= 0.005:
                return self._hold(f"{verb} rejected: total exposure {exposure:.0%} at max {cfg.max_total_exposure_pct:.0%}")

            if cfg.is_futures and cfg.risk_based_sizing:
                return self._risk_sized(verb, side, decision, price, sl, tp, stop_dist, fees, rr, conf,
                                        equity, positions, room, self._streak_mult(state))

            if cfg.is_futures:
                # the stop must trigger well before the exchange would liquidate the position
                liq = cfg.liquidation_distance()
                if stop_dist >= 0.5 * liq:
                    return self._hold(f"{verb} rejected: stop {stop_dist:.2%} too close to liquidation "
                                      f"(~{liq:.1%} away at {cfg.leverage}x)")

            size = _num(decision.get("position_size_pct")) or 0
            if size > 1:  # model answered in percent instead of a fraction
                size /= 100
            size = min(size, cfg.max_position_pct) * self._streak_mult(state)
            capped = size > room
            size = min(size, room)
            if size <= 0:
                return self._hold(f"{verb} rejected: position size is zero")

            lev = f", {cfg.leverage}x" if cfg.is_futures else ""
            return (
                {"action": "BUY" if side == "long" else "SHORT", "side": side, "size_pct": size,
                 "stop_loss": sl, "take_profit": tp, "confidence": conf,
                 **({"leverage": cfg.leverage} if cfg.is_futures else {})},
                f"{verb} approved: {'margin ' if cfg.is_futures else ''}size {size:.1%}"
                f"{' (capped by total exposure)' if capped else ''}{lev}, stop {stop_dist:.2%}, R:R {rr:.2f}",
            )

        if action in ("ADD", "SCALE_IN", "ADD_TO_POSITION"):
            return self._check_add(decision, price, state, equity, pos, council, market)

        if action in ("CLOSE", "CLOSE_LONG", "CLOSE_SHORT", "SELL"):
            if not pos:
                return self._hold(f"CLOSE ignored: no open position in {symbol}")
            return {"action": "CLOSE"}, "CLOSE approved"

        if action == "ADJUST_STOP":
            if not pos:
                return self._hold(f"ADJUST_STOP ignored: no open position in {symbol}")
            new_sl = _num(decision.get("stop_loss"))
            new_tp = _num(decision.get("take_profit"))
            out = {"action": "ADJUST_STOP", "stop_loss": pos["stop_loss"], "take_profit": pos["take_profit"]}
            notes = []
            short = pos_side == "short"
            # stops only ever move in the trade's favour: up for longs, down for shorts
            tighter = new_sl and ((price < new_sl < pos["stop_loss"]) if short else (pos["stop_loss"] < new_sl < price))
            if tighter:
                out["stop_loss"] = new_sl
                notes.append(f"stop {'lowered' if short else 'raised'} to {new_sl}")
            elif new_sl:
                notes.append("stop change rejected (stops only move in the trade's favour and must stay "
                             f"{'above' if short else 'below'} price)")
            if new_tp and ((new_tp < price) if short else (new_tp > price)):
                out["take_profit"] = new_tp
                notes.append(f"take profit set to {new_tp}")
            return out, "; ".join(notes) or "nothing changed"

        return self._hold("Judge chose HOLD")

    # ------------------------------------------------------------------ futures risk-based sizing
    def _risk_sized(self, verb, side, decision, price, sl, tp, stop_dist, fees, rr, conf, equity, positions, room,
                    streak_mult=1.0):
        """Size from the $ risk budget; pick the leverage; lower it until liquidation is far behind the stop."""
        cfg = self.cfg
        # 1. risk budget for this trade (fraction of equity lost if the stop is hit, fees included)
        risk = _num(decision.get("risk_pct"))
        if risk is None:
            risk = cfg.risk_per_trade_pct
        if risk > 1:  # answered in percent
            risk /= 100
        risk = min(max(risk, MIN_RISK), cfg.max_risk_per_trade_pct) * streak_mult
        open_risk = open_risk_pct(positions, equity, cfg.trade_fee_rate)
        risk_room = cfg.max_total_risk_pct - open_risk
        if risk_room < MIN_RISK:
            return self._hold(f"{verb} rejected: open risk {open_risk:.1%} at max {cfg.max_total_risk_pct:.1%} "
                              "(sum of losses if every open stop is hit)")
        risk_capped = risk > risk_room
        risk = min(risk, risk_room)

        # 2. leverage: the Judge's choice within MIN..MAX, then lowered to the safe value for this stop
        wanted = _num(decision.get("leverage")) or cfg.leverage
        lev = int(min(max(wanted, cfg.min_leverage), cfg.max_leverage))
        safe = cfg.safe_leverage_for_stop(stop_dist)
        lowered = safe < lev
        lev = min(lev, safe)
        if lev < cfg.min_leverage:
            return self._hold(f"{verb} rejected: stop {stop_dist:.2%} is too wide for even "
                              f"{cfg.min_leverage}x (liquidation would be too close)")

        # 3. position size from the risk: notional x (stop + fees) = equity x risk
        notional = equity * risk / (stop_dist + fees)
        margin_pct = notional / lev / max(equity, 1e-9)
        cap = min(cfg.max_position_pct, room)
        size_capped = margin_pct > cap
        if size_capped:  # margin limit binds: smaller position, smaller real risk
            margin_pct = cap
            risk = margin_pct * lev * (stop_dist + fees)
        if margin_pct <= 0:
            return self._hold(f"{verb} rejected: position size is zero")

        notes = []
        if lowered:
            notes.append(f"leverage lowered to {lev}x for a {stop_dist:.2%} stop")
        if risk_capped:
            notes.append("risk capped by total open risk")
        if size_capped:
            notes.append("size capped by margin limits")
        liq = cfg.liquidation_distance_at(lev)
        return (
            {"action": "BUY" if side == "long" else "SHORT", "side": side, "size_pct": margin_pct,
             "leverage": lev, "risk_pct": risk, "stop_loss": sl, "take_profit": tp, "confidence": conf},
            f"{verb} approved: {lev}x, risk {risk:.2%} of equity, margin {margin_pct:.1%}, "
            f"stop {stop_dist:.2%} (liquidation ~{liq:.1%}), R:R {rr:.2f} after fees"
            + (f" [{'; '.join(notes)}]" if notes else ""),
        )

    # ------------------------------------------------------------------ trade quality
    @staticmethod
    def _confluence_problem(side, council):
        """A trade needs the chart and the debate on its side. Returns why not, or None."""
        tech = council.get("technical") or {}
        bull, bear = council.get("bull") or {}, council.get("bear") or {}
        if "error" in tech:
            return "technical analysis missing"
        score = _num(tech.get("score")) or 0
        bias = str(tech.get("bias", "")).lower()
        if side == "long" and (bias == "bearish" or score <= -0.2):
            return f"technical analyst is bearish ({score:+.2f})"
        if side == "short" and (bias == "bullish" or score >= 0.2):
            return f"technical analyst is bullish ({score:+.2f})"
        news = council.get("news") or {}
        nscore = _num(news.get("score"))
        if nscore is not None and ((side == "long" and nscore <= -0.6) or (side == "short" and nscore >= 0.6)):
            return f"news/sentiment strongly against it ({nscore:+.2f})"
        bc, sc = _num(bull.get("conviction")), _num(bear.get("conviction"))
        if bc is not None and sc is not None:
            if side == "long" and bc < sc:
                return f"bear case stronger ({sc:.2f} vs bull {bc:.2f})"
            if side == "short" and sc < bc:
                return f"bull case stronger ({bc:.2f} vs bear {sc:.2f})"
        return None

    def _streak_mult(self, state):
        """LOSS_STREAK_N: smaller positions after a run of losses (until the next win)."""
        cfg = self.cfg
        if cfg.loss_streak_n > 0 and (state.get("loss_streak") or 0) >= cfg.loss_streak_n:
            return min(max(cfg.loss_streak_size_mult, 0.0), 1.0)
        return 1.0

    # ------------------------------------------------------------------ market direction
    def _against_market(self, side, market):
        """MARKET_FILTER: most coins move with BTC, so don't buy while it falls or short while it rises."""
        cfg = self.cfg
        if not cfg.market_filter:
            return None
        regime = (market or {}).get("market_regime")
        name = f"{cfg.market_filter_symbol.split('/')[0]} {cfg.higher_timeframe}"
        if regime == "down" and side == "long":
            return f"market filter: {name} is in a downtrend (no new longs)"
        if regime == "up" and side == "short":
            return f"market filter: {name} is in an uptrend (no new shorts)"
        return None

    # ------------------------------------------------------------------ noise and chasing
    def _noise_or_chase(self, side, stop_dist, market):
        """Stops inside normal hourly noise get hit for nothing; entries after a big move catch the bounce."""
        cfg = self.cfg
        mk = market or {}
        ind = (mk.get("indicators") or {}).get(cfg.timeframe) or {}
        atr = _num(ind.get("atr_pct"))
        if atr and cfg.min_stop_atr > 0:
            need = cfg.min_stop_atr * atr / 100
            if stop_dist < need * 0.98:
                return (f"stop {stop_dist:.2%} is inside normal price noise; it needs at least "
                        f"{cfg.min_stop_atr}x the 1h ATR ({need:.2%})")
        chg, rsi = _num(mk.get("change_24h_pct")), _num(ind.get("rsi14"))
        if chg is not None and rsi is not None and cfg.chase_max_24h_pct > 0:
            if side == "short" and chg <= -cfg.chase_max_24h_pct and rsi < cfg.chase_rsi:
                return f"chasing: already {chg:+.1f}% in 24h with RSI {rsi:.0f}, a bounce is likely"
            if side == "long" and chg >= cfg.chase_max_24h_pct and rsi > 100 - cfg.chase_rsi:
                return f"chasing: already {chg:+.1f}% in 24h with RSI {rsi:.0f}, a pullback is likely"
        return None

    # ------------------------------------------------------------------ scale in (add to a losing position)
    def _check_add(self, decision, price, state, equity, pos, council, market):
        """Add once to a position that is under water to improve its average entry, WITHOUT ever moving the
        stop and without the combined position risking more than one trade's budget at that stop."""
        cfg = self.cfg
        daily = state["daily"]
        if not pos:
            return self._hold("ADD ignored: no open position in this pair")
        side = pos.get("side", "long")
        if pos.get("adds", 0) >= cfg.max_adds:
            return self._hold(f"ADD rejected: already added {pos.get('adds', 0)} time(s) (max {cfg.max_adds})")
        if daily["realized_pnl"] <= -cfg.daily_loss_limit_pct * max(daily.get("start_equity") or equity, 1e-9):
            return self._hold("ADD rejected: daily loss limit hit")
        if state.get("halted"):
            return self._hold("ADD rejected: trading paused after the drawdown limit was hit")
        entry, stop = pos["entry_price"], pos["stop_loss"]
        losing = price > entry if side == "short" else price < entry
        if not losing:
            return self._hold("ADD rejected: only adds to a position that is under water (entry gets closer)")
        toward_stop = abs(price - entry) / abs(stop - entry) if stop != entry else 1
        if toward_stop > cfg.add_max_toward_stop:
            return self._hold(f"ADD rejected: price is {toward_stop:.0%} of the way to the stop "
                              f"(max {cfg.add_max_toward_stop:.0%}); too late to add")
        conf = _num(decision.get("confidence")) or 0
        if conf < cfg.min_confidence:
            return self._hold(f"ADD rejected: confidence {conf:.2f} < {cfg.min_confidence}")
        if cfg.require_confluence and council is not None:
            why = self._confluence_problem(side, council)
            if why:
                return self._hold(f"ADD rejected: thesis not confirmed - {why}")
        new_sl = _num(decision.get("stop_loss"))
        if new_sl and abs(new_sl - stop) / stop > 1e-6:
            return self._hold("ADD rejected: the stop may not move when adding")

        # how much can be added so that the WHOLE position loses at most one trade's budget at the stop
        fee = cfg.trade_fee_rate
        cur_risk = abs(entry - stop) * pos["qty"] + 2 * fee * entry * pos["qty"]
        budget = cfg.max_risk_per_trade_pct * equity
        others = [p for p in (state.get("positions") or []) if p is not pos]
        total_room = cfg.max_total_risk_pct * equity - open_risk_pct(others, equity, fee) * equity
        allowed = min(budget, total_room) - cur_risk
        per_unit = abs(price - stop) + 2 * fee * price
        if allowed <= 0 or per_unit <= 0:
            return self._hold("ADD rejected: the position already uses its whole risk budget")
        qty = allowed / per_unit
        lev = int(pos.get("leverage") or 1)
        add_margin = qty * price / lev
        room = cfg.max_total_exposure_pct * equity - sum(p.get("cost") or 0 for p in (state.get("positions") or []))
        cap = min(cfg.max_position_pct * equity - (pos.get("cost") or 0), room)
        if add_margin > cap:
            qty = max(cap, 0) * lev / price
            add_margin = qty * price / lev
        if qty <= 0:
            return self._hold("ADD rejected: no margin room left")
        new_qty = pos["qty"] + qty
        new_entry = (entry * pos["qty"] + price * qty) / new_qty
        if cfg.is_futures:
            # liquidation of the combined position must stay well beyond the (unchanged) stop
            margin = (pos.get("margin") or pos.get("cost") or 0) + add_margin
            buffer = (margin - cfg.maintenance_margin_rate * new_qty * new_entry) / new_qty
            liq = new_entry + buffer if side == "short" else new_entry - buffer
            if abs(liq - new_entry) < 2 * abs(stop - new_entry):
                return self._hold("ADD rejected: liquidation would come too close to the stop")
        risk_after = (abs(new_entry - stop) * new_qty + 2 * fee * new_entry * new_qty) / max(equity, 1e-9)
        return ({"action": "ADD", "side": side, "qty": qty, "stop_loss": stop, "take_profit": pos["take_profit"],
                 "confidence": conf, "new_entry": new_entry, "risk_pct": risk_after},
                f"ADD approved: +{qty:.6g} at {price:.6g}, average entry {entry:.6g} -> {new_entry:.6g}, "
                f"stop unchanged at {stop:.6g}, risk at stop {risk_after:.2%} of equity")
