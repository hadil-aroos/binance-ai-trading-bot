"""Order execution: simulated (paper) or real Binance (testnet / live), spot or USDT-M futures.

Every executor has the same interface, used by main.py:
    price(symbol)                     last price
    quote_balance()                   free USDT (spot) / free wallet balance not locked as margin (futures)
    open(symbol, side, alloc, price)  side "long" | "short"; alloc = USDT spent (spot) or margin (futures)
    close(pos, price)                 flattens the position, returns {"price", "proceeds", ...}
    position_value(pos, price)        what the position adds to equity right now

Live futures executors also keep a real STOP and TARGET order on Binance for every position
(protect / update_protection / cancel_protection), so exits survive the bot or server going down,
and can list what the exchange actually holds (exchange_positions) for reconciliation.

Order-size rules (minimum quantity, minimum order value, step sizes) are applied in paper mode too,
so paper results only contain trades Binance would accept.
"""
import ccxt


class OrderRejected(Exception):
    """An order Binance would refuse (too small, too large, ...). The trade is skipped, nothing is sent."""


def _dir(side):
    return -1 if side == "short" else 1


def liquidation_price(entry, qty, margin, notional, side, mmr):
    """Isolated-margin liquidation price: the move that eats the margin down to maintenance."""
    buffer = (margin - mmr * notional) / qty
    return entry - buffer if side != "short" else entry + buffer


def check_order_limits(market, qty, price):
    """Raise OrderRejected if Binance would refuse a market order of `qty` at `price`."""
    lim = market.get("limits") or {}
    amin = (lim.get("amount") or {}).get("min")
    mmax = (lim.get("market") or {}).get("max") or (lim.get("amount") or {}).get("max")
    cmin = (lim.get("cost") or {}).get("min")
    if qty <= 0:
        raise OrderRejected("quantity rounds down to zero at this size")
    if amin and qty < amin:
        raise OrderRejected(f"quantity {qty:.8g} below Binance minimum {amin}")
    if mmax and qty > mmax:
        raise OrderRejected(f"quantity {qty:.8g} above Binance market-order maximum {mmax}")
    if cmin and qty * price < cmin:
        raise OrderRejected(f"order value {qty * price:.2f} below Binance minimum {cmin}")


def _round_qty(ex, symbol, qty):
    """Round DOWN to the pair's step size, like Binance does."""
    if ex is None:
        return qty
    return float(ex.amount_to_precision(symbol, qty))


def _market(ex, symbol):
    if ex is None:
        return None
    if not getattr(ex, "markets", None):
        ex.load_markets()
    return ex.market(symbol)


# ----------------------------------------------------------------------------- spot
class PaperExecutor:
    """Spot: simulated fills at the current mainnet price with fees. No keys needed."""

    def __init__(self, cfg, state: dict, data_ex):
        self.cfg = cfg
        self.state = state
        self.ex = data_ex
        state.setdefault("paper_balance", cfg.paper_start_balance)

    def price(self, symbol=None) -> float:
        return float(self.ex.fetch_ticker(symbol or self.cfg.symbol)["last"])

    def quote_balance(self) -> float:
        return float(self.state["paper_balance"])

    def market_buy(self, quote_amount: float, price: float, symbol=None) -> dict:
        symbol = symbol or self.cfg.symbol
        quote_amount = min(quote_amount, self.state["paper_balance"])
        market = _market(self.ex, symbol)
        if market:
            check_order_limits(market, _round_qty(self.ex, symbol, quote_amount / price), price)
        qty = quote_amount * (1 - self.cfg.fee_rate) / price
        self.state["paper_balance"] -= quote_amount
        return {"qty": qty, "price": price, "cost": quote_amount}

    def market_sell(self, qty: float, price: float, symbol=None) -> dict:
        proceeds = qty * price * (1 - self.cfg.fee_rate)
        self.state["paper_balance"] += proceeds
        return {"qty": qty, "price": price, "proceeds": proceeds}

    # shared interface
    def open(self, symbol, side, alloc, price, leverage=None):
        if side != "long":
            raise OrderRejected("spot cannot short")
        return {**self.market_buy(alloc, price, symbol), "side": "long"}

    def close(self, pos, price):
        return self.market_sell(pos["qty"], price, pos["symbol"])

    def add(self, pos, qty, price):
        """Scale in: buy `qty` more at market. Returns what was added."""
        fill = self.market_buy(qty * price, price, pos["symbol"])
        return {"qty": fill["qty"], "price": fill["price"], "cost": fill["cost"], "margin": 0.0,
                "order_id": fill.get("order_id")}

    def position_value(self, pos, price):
        return pos["qty"] * price


class BinanceExecutor:
    """Real spot orders on Binance. mode='testnet' uses testnet.binance.vision.

    With SPOT_EXCHANGE_STOPS (default on) every position gets ONE OCO sell order on Binance: a stop-loss leg
    below the price and a take-profit (LIMIT_MAKER) leg above it. When one leg fills Binance cancels the other,
    so exits survive the bot or server going down. An OCO locks the coins it sells, so it has to be cancelled
    before the bot sells them itself or moves the stop: unlike futures there is a moment between cancel and
    re-place. The bot keeps checking stops every CHECK_SECONDS as a second line of defence."""

    def __init__(self, cfg, exchange=None):
        if exchange is None and (not cfg.binance_api_key or not cfg.binance_api_secret):
            raise SystemExit("BINANCE_API_KEY / BINANCE_API_SECRET are required for testnet/live mode")
        self.cfg = cfg
        self.ex = exchange or ccxt.binance({
            "apiKey": cfg.binance_api_key,
            "secret": cfg.binance_api_secret,
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        })
        if exchange is None and cfg.mode == "testnet":
            self.ex.set_sandbox_mode(True)
        self.ex.load_markets()
        self.exchange_stops = bool(getattr(cfg, "spot_exchange_stops", True))

    def has_symbol(self, symbol) -> bool:
        """Testnet lists far fewer pairs than mainnet."""
        return symbol in self.ex.markets

    def price(self, symbol=None) -> float:
        return float(self.ex.fetch_ticker(symbol or self.cfg.symbol)["last"])

    def _free(self, asset: str) -> float:
        return float(self.ex.fetch_balance()["free"].get(asset, 0) or 0)

    def quote_balance(self) -> float:
        return self._free(self.cfg.quote_asset)

    def market_buy(self, quote_amount: float, price: float, symbol=None) -> dict:
        symbol = symbol or self.cfg.symbol
        market = self.ex.market(symbol)
        base = market["base"]
        check_order_limits(market, _round_qty(self.ex, symbol, quote_amount / price), price)
        base_before = self._free(base)
        cost = float(self.ex.cost_to_precision(symbol, quote_amount))
        try:
            order = self.ex.create_market_buy_order_with_cost(symbol, cost)
        except (AttributeError, ccxt.NotSupported):
            amount = float(self.ex.amount_to_precision(symbol, cost / price))
            order = self.ex.create_market_buy_order(symbol, amount)
        avg = float(order.get("average") or price)
        # actual quantity received after fees taken in the base asset
        qty = max(self._free(base) - base_before, 0) or float(order.get("filled") or 0)
        return {"qty": qty, "price": avg, "cost": float(order.get("cost") or cost), "order_id": order.get("id")}

    def market_sell(self, qty: float, price: float, symbol=None) -> dict:
        symbol = symbol or self.cfg.symbol
        base = self.ex.market(symbol)["base"]
        qty = min(qty, self._free(base))
        amount = float(self.ex.amount_to_precision(symbol, qty))
        order = self.ex.create_market_sell_order(symbol, amount)
        avg = float(order.get("average") or price)
        proceeds = float(order.get("cost") or amount * avg) * (1 - self.cfg.fee_rate)
        return {"qty": amount, "price": avg, "proceeds": proceeds, "order_id": order.get("id")}

    open = PaperExecutor.open
    add = PaperExecutor.add
    position_value = PaperExecutor.position_value

    def close(self, pos, price):
        """Sell the position at market. If its OCO already sold it on Binance, report that fill instead."""
        if pos.get("oco_id"):
            done = self._closed_by_oco(pos)
            if done:
                return done
            ref = dict(pos)                # keep the order ids: the OCO may fill while it is being cancelled
            self.cancel_protection(pos)    # frees the locked coins so they can be sold
            done = self._closed_by_oco(ref)
            if done:
                return done
        return self.market_sell(pos["qty"], price, pos["symbol"])

    def exchange_positions(self):
        """Spot 'positions' = base-asset balances (free + locked) big enough to sell. Smaller leftovers
        ('dust', e.g. what step-size rounding leaves after a stop or target sells) are not positions."""
        bal = self.ex.fetch_balance()
        totals = bal.get("total") or {}
        out = []
        for asset, amount in totals.items():
            if asset == self.cfg.quote_asset or not amount:
                continue
            sym = f"{asset}/{self.cfg.quote_asset}"
            if sym in self.ex.markets:
                lim = self.ex.markets[sym].get("limits") or {}
                if float(amount) < ((lim.get("amount") or {}).get("min") or 0):
                    continue
                cmin = (lim.get("cost") or {}).get("min")
                if cmin:
                    try:
                        if float(amount) * self.price(sym) < cmin:
                            continue
                    except ccxt.BaseError:
                        pass  # no price: keep it, better flagged than ignored
                out.append({"symbol": sym, "qty": float(amount), "side": "long"})
        return out

    # ---- exchange-side stop + target: one OCO sell order per position
    def _api(self, name, path, method, params):
        """Binance endpoint through ccxt's implicit method, or its generic request() on older ccxt."""
        fn = getattr(self.ex, name, None)
        if fn is not None:
            return fn(params)
        return self.ex.request(path, "private", method, params)

    def _stop_leg(self, symbol, stop):
        """Market stop (STOP_LOSS) if the pair allows it - it always exits - else a stop-limit a bit below."""
        market = self.ex.market(symbol)
        types = (market.get("info") or {}).get("orderTypes") or []
        stop_px = self.ex.price_to_precision(symbol, stop)
        if not types or "STOP_LOSS" in types:
            return {"belowType": "STOP_LOSS", "belowStopPrice": stop_px}
        limit = self.ex.price_to_precision(symbol, stop * (1 - self.cfg.spot_stop_limit_slippage))
        return {"belowType": "STOP_LOSS_LIMIT", "belowStopPrice": stop_px, "belowPrice": limit,
                "belowTimeInForce": "GTC"}

    def _place_oco(self, pos, stop_loss, take_profit):
        """Place the OCO for the coins held (never more than are free). Returns the ids to store on pos."""
        sym = pos["symbol"]
        market = self.ex.market(sym)
        qty = float(self.ex.amount_to_precision(sym, min(pos["qty"], self._free(market["base"]))))
        check_order_limits(market, qty, stop_loss)
        res = self._api("privatePostOrderListOco", "orderList/oco", "POST", {
            "symbol": market["id"], "side": "SELL", "quantity": self.ex.amount_to_precision(sym, qty),
            "aboveType": "LIMIT_MAKER", "abovePrice": self.ex.price_to_precision(sym, take_profit),
            **self._stop_leg(sym, stop_loss)})
        ids = {"oco_id": str(res["orderListId"]), "sl_order_id": None, "tp_order_id": None}
        for r in res.get("orderReports") or []:
            key = "sl_order_id" if str(r.get("type", "")).startswith("STOP") else "tp_order_id"
            ids[key] = str(r.get("orderId"))
        if not ids["sl_order_id"] or not ids["tp_order_id"]:  # no reports: order of the legs is not guaranteed
            legs = [str(o.get("orderId")) for o in res.get("orders") or []]
            ids["sl_order_id"], ids["tp_order_id"] = (legs + [None, None])[:2]
        return ids

    def protect(self, pos):
        """Place the stop-loss + take-profit OCO on Binance for a newly opened position."""
        pos.update(self._place_oco(pos, pos["stop_loss"], pos["take_profit"]))
        return True

    def _oco_status(self, pos):
        """'open' while Binance is still working the OCO, 'done' once it filled or was cancelled, None if unknown."""
        if not pos.get("oco_id"):
            return None
        try:
            r = self._api("privateGetOrderList", "orderList", "GET", {"orderListId": pos["oco_id"]})
        except ccxt.BaseError:
            return None
        return "open" if r.get("listOrderStatus") == "EXECUTING" else "done"

    def _oco_fill(self, pos):
        """If a leg of the OCO filled: (average price, quote received, 'stop loss'|'take profit'), else Nones."""
        for oid in (pos.get("sl_order_id"), pos.get("tp_order_id")):
            if not oid:
                continue
            try:
                o = self.ex.fetch_order(oid, pos["symbol"])
            except ccxt.BaseError:
                continue
            if o.get("status") == "closed" and float(o.get("filled") or 0) > 0:
                kind = str((o.get("info") or {}).get("type") or o.get("type") or "").upper()
                label = "stop loss" if kind.startswith("STOP") else "take profit"
                avg = float(o.get("average") or o.get("price") or 0) or None
                return avg, float(o.get("cost") or 0) or None, label
        return None, None, None

    def _closed_by_oco(self, pos):
        """The close() result if the OCO already sold the position, else None."""
        if self._oco_status(pos) == "open":
            return None
        px, cost, label = self._oco_fill(pos)
        if not label:
            return None
        px = px or (pos["stop_loss"] if label == "stop loss" else pos["take_profit"])
        proceeds = (cost or pos["qty"] * px) * (1 - self.cfg.fee_rate)
        return {"qty": pos["qty"], "price": px, "proceeds": proceeds, "already_closed": label}

    def closed_by_exchange(self, pos) -> bool:
        """True if the position's OCO already sold it on Binance (used by the bot's exchange sync)."""
        return pos.get("oco_id") is not None and self._oco_status(pos) == "done" and bool(self._oco_fill(pos)[2])

    def cancel_protection(self, pos):
        if pos.get("oco_id"):
            try:
                self._api("privateDeleteOrderList", "orderList", "DELETE",
                          {"symbol": self.ex.market(pos["symbol"])["id"], "orderListId": pos["oco_id"]})
            except ccxt.BaseError:
                pass  # already filled or cancelled; callers check what happened
        pos["oco_id"] = pos["sl_order_id"] = pos["tp_order_id"] = None

    def _replace_oco(self, pos, stop_loss, take_profit) -> bool:
        """Cancel the OCO, then place a new one (the old one locks the coins). If the new one is refused the
        old stop/target is put back and the error re-raised. False if the old OCO filled meanwhile."""
        if pos.get("oco_id"):
            ref = dict(pos)
            self.cancel_protection(pos)
            if self._oco_fill(ref)[2]:  # sold just before the cancel: keep the ids so the sync records it
                pos.update(oco_id=ref["oco_id"], sl_order_id=ref["sl_order_id"], tp_order_id=ref["tp_order_id"])
                return False
        try:
            pos.update(self._place_oco(pos, stop_loss, take_profit))
        except Exception as exc:
            try:
                pos.update(self._place_oco(pos, pos["stop_loss"], pos["take_profit"]))
            except Exception:
                raise RuntimeError(f"new stop/target refused ({type(exc).__name__}: {exc}) and the old one "
                                   "could not be restored - the bot is enforcing them itself") from exc
            raise
        return True

    def update_protection(self, pos, stop_loss=None, take_profit=None):
        new_sl = pos["stop_loss"] if stop_loss is None else stop_loss
        new_tp = pos["take_profit"] if take_profit is None else take_profit
        if new_sl == pos["stop_loss"] and new_tp == pos["take_profit"]:
            return
        if self._replace_oco(pos, new_sl, new_tp):
            pos["stop_loss"], pos["take_profit"] = new_sl, new_tp

    def resize_protection(self, pos):
        """After an add: one OCO covering the whole (bigger) position."""
        self._replace_oco(pos, pos["stop_loss"], pos["take_profit"])

    def ensure_protection(self, pos):
        """Re-place the OCO if it is missing on Binance (after a restart or a failed re-place). Returns notes."""
        status = self._oco_status(pos)
        if status == "open":
            return []
        if status == "done" and self._oco_fill(pos)[2]:
            return []  # it sold the position: the bot's exchange sync records the close
        pos.update(self._place_oco(pos, pos["stop_loss"], pos["take_profit"]))
        return ["re-placed stop/target (OCO) order"]

    def account_summary(self):
        """Read-only snapshot for `main.py --check-exchange`."""
        bal = self.ex.fetch_balance()
        q = self.cfg.quote_asset
        return {f"{q.lower()}_free": (bal.get("free") or {}).get(q), f"{q.lower()}_total": (bal.get("total") or {}).get(q),
                "positions": self.exchange_positions(), "open_orders": len(self.ex.fetch_open_orders())}


# ----------------------------------------------------------------------------- futures
class PaperFuturesExecutor:
    """USDT-M perpetual futures, simulated: isolated margin, leverage, long/short, taker fees,
    funding every 8h (applied by the bot) and liquidation. Prices come from Binance futures."""

    exchange_stops = False  # the bot itself enforces stops in paper mode

    def __init__(self, cfg, state: dict, data_ex):
        self.cfg = cfg
        self.state = state
        self.ex = data_ex
        state.setdefault("paper_balance", cfg.paper_start_balance)

    def price(self, symbol=None) -> float:
        return float(self.ex.fetch_ticker(symbol or self.cfg.symbol)["last"])

    def quote_balance(self) -> float:
        return float(self.state["paper_balance"])

    def funding_rate(self, symbol) -> float:
        return float(self.ex.fetch_funding_rate(symbol).get("fundingRate") or 0)

    def open(self, symbol, side, alloc, price, leverage=None):
        lev = int(leverage or self.cfg.leverage)
        fee_rate = self.cfg.futures_fee_rate
        # margin + opening fee must fit in the free balance
        margin = min(alloc, self.state["paper_balance"] / (1 + lev * fee_rate))
        qty = _round_qty(self.ex, symbol, margin * lev / price)
        market = _market(self.ex, symbol)
        if market:
            check_order_limits(market, qty, price)
        notional = qty * price
        margin = notional / lev
        fee = notional * fee_rate
        self.state["paper_balance"] -= margin + fee
        liq = liquidation_price(price, qty, margin, notional, side, self.cfg.maintenance_margin_rate)
        return {"qty": qty, "price": price, "cost": margin + fee, "margin": margin, "notional": notional,
                "leverage": lev, "side": side, "liquidation_price": liq, "open_fee": fee}

    def close(self, pos, price):
        pnl = _dir(pos.get("side")) * (price - pos["entry_price"]) * pos["qty"]
        fee = pos["qty"] * price * self.cfg.futures_fee_rate
        proceeds = max(pos["margin"] + pnl - fee, 0.0)  # isolated: never lose more than the margin
        self.state["paper_balance"] += proceeds
        return {"qty": pos["qty"], "price": price, "proceeds": proceeds, "close_fee": fee}

    def add(self, pos, qty, price):
        """Scale in at the position's leverage: adds size AND margin (isolated), pays the taker fee."""
        lev = int(pos.get("leverage") or self.cfg.leverage)
        qty = _round_qty(self.ex, pos["symbol"], qty)
        market = _market(self.ex, pos["symbol"])
        if market:
            check_order_limits(market, qty, price)
        notional = qty * price
        margin = notional / lev
        fee = notional * self.cfg.futures_fee_rate
        if margin + fee > self.state["paper_balance"]:
            raise OrderRejected("not enough free balance to add")
        self.state["paper_balance"] -= margin + fee
        return {"qty": qty, "price": price, "cost": margin + fee, "margin": margin, "notional": notional}

    def position_value(self, pos, price):
        return max(pos["margin"] + _dir(pos.get("side")) * (price - pos["entry_price"]) * pos["qty"], 0.0)

    def apply_funding(self, pos, rate, price):
        """Longs pay shorts when the rate is positive. Taken from (or added to) the position margin."""
        payment = _dir(pos.get("side")) * rate * pos["qty"] * price
        pos["margin"] -= payment
        pos["funding_paid"] = pos.get("funding_paid", 0.0) + payment
        pos["liquidation_price"] = liquidation_price(pos["entry_price"], pos["qty"], pos["margin"],
                                                     pos["notional"], pos.get("side"),
                                                     self.cfg.maintenance_margin_rate)
        return payment


class BinanceFuturesExecutor:
    """Real USDT-M futures orders (isolated margin). mode='testnet' uses Binance's futures demo trading.

    Every position gets two reduce-only trigger orders on Binance (stop loss and take profit, triggered
    on MARK price), so it stays protected if the bot is down. If they cannot be placed the bot closes
    the position at once (see Bot.open_position). Run on testnet under supervision before going live."""

    exchange_stops = True

    def __init__(self, cfg, exchange=None):
        if exchange is None and (not cfg.binance_api_key or not cfg.binance_api_secret):
            raise SystemExit("BINANCE_API_KEY / BINANCE_API_SECRET are required for testnet/live mode")
        self.cfg = cfg
        self.ex = exchange or ccxt.binanceusdm({
            "apiKey": cfg.binance_api_key,
            "secret": cfg.binance_api_secret,
            "enableRateLimit": True,
        })
        if exchange is None and cfg.mode == "testnet":
            try:
                self.ex.enable_demo_trading(True)
            except (AttributeError, ccxt.NotSupported):
                self.ex.set_sandbox_mode(True)
        self.ex.load_markets()
        self._prepared = {}  # symbol -> leverage currently set on Binance

    # ---- read-only
    def has_symbol(self, symbol) -> bool:
        return symbol in self.ex.markets

    def price(self, symbol=None) -> float:
        return float(self.ex.fetch_ticker(symbol or self.cfg.symbol)["last"])

    def quote_balance(self) -> float:
        return float(self.ex.fetch_balance()["free"].get(self.cfg.quote_asset, 0) or 0)

    def funding_rate(self, symbol) -> float:
        return float(self.ex.fetch_funding_rate(symbol).get("fundingRate") or 0)

    def exchange_positions(self):
        """What Binance actually holds: [{"symbol", "side", "qty", "entry_price"}]."""
        out = []
        for p in self.ex.fetch_positions():
            qty = abs(float(p.get("contracts") or 0))
            if qty > 0:
                out.append({"symbol": p["symbol"], "side": p.get("side") or "long", "qty": qty,
                            "entry_price": float(p.get("entryPrice") or 0)})
        return out

    def exchange_position(self, symbol):
        return next((p for p in self.exchange_positions() if p["symbol"] == symbol), None)

    # ---- orders
    def _prepare(self, symbol, lev):
        if self._prepared.get(symbol) == lev:
            return
        if symbol not in self._prepared:
            try:
                self.ex.set_margin_mode("isolated", symbol)
            except ccxt.BaseError:
                pass  # already isolated
        try:
            self.ex.set_leverage(lev, symbol)
        except ccxt.BaseError as exc:
            raise OrderRejected(f"Binance refused {lev}x leverage on {symbol}: {exc}")
        self._prepared[symbol] = lev

    def open(self, symbol, side, alloc, price, leverage=None):
        lev = int(leverage or self.cfg.leverage)
        amount = _round_qty(self.ex, symbol, alloc * lev / price)
        check_order_limits(self.ex.market(symbol), amount, price)  # before anything is sent
        self._prepare(symbol, lev)
        order = self.ex.create_order(symbol, "market", "buy" if side == "long" else "sell", amount)
        avg = float(order.get("average") or price)
        filled = float(order.get("filled") or amount)
        notional = filled * avg
        margin = notional / lev
        fee = notional * self.cfg.futures_fee_rate
        liq = liquidation_price(avg, filled, margin, notional, side, self.cfg.maintenance_margin_rate)
        return {"qty": filled, "price": avg, "cost": margin + fee, "margin": margin, "notional": notional,
                "leverage": lev, "side": side, "liquidation_price": liq, "open_fee": fee,
                "order_id": order.get("id")}

    def _trigger_order(self, pos, kind, trigger):
        """Reduce-only market order that fires when MARK price reaches `trigger`."""
        sym = pos["symbol"]
        side = "sell" if pos.get("side") != "short" else "buy"
        key = "stopLossPrice" if kind == "sl" else "takeProfitPrice"
        params = {key: float(self.ex.price_to_precision(sym, trigger)), "reduceOnly": True,
                  "workingType": "MARK_PRICE"}
        return self.ex.create_order(sym, "market", side, pos["qty"], None, params)

    def protect(self, pos):
        """Place the stop-loss and take-profit orders on Binance for a newly opened position."""
        sl = self._trigger_order(pos, "sl", pos["stop_loss"])
        pos["sl_order_id"] = sl.get("id")
        tp = self._trigger_order(pos, "tp", pos["take_profit"])
        pos["tp_order_id"] = tp.get("id")
        return True

    def _cancel(self, symbol, order_id):
        if not order_id:
            return
        for params in ({}, {"trigger": True}):  # conditional orders may live in Binance's algo-order book
            try:
                self.ex.cancel_order(order_id, symbol, params)
                return
            except ccxt.OrderNotFound:
                continue
            except ccxt.BaseError:
                continue

    def cancel_protection(self, pos):
        self._cancel(pos["symbol"], pos.get("sl_order_id"))
        self._cancel(pos["symbol"], pos.get("tp_order_id"))
        pos["sl_order_id"] = pos["tp_order_id"] = None

    def update_protection(self, pos, stop_loss=None, take_profit=None):
        """Place the NEW order first, then cancel the old one, so the position is never unprotected."""
        if stop_loss is not None and stop_loss != pos["stop_loss"]:
            new = self._trigger_order(pos, "sl", stop_loss)
            self._cancel(pos["symbol"], pos.get("sl_order_id"))
            pos["sl_order_id"], pos["stop_loss"] = new.get("id"), stop_loss
        if take_profit is not None and take_profit != pos["take_profit"]:
            new = self._trigger_order(pos, "tp", take_profit)
            self._cancel(pos["symbol"], pos.get("tp_order_id"))
            pos["tp_order_id"], pos["take_profit"] = new.get("id"), take_profit

    def _order_status(self, symbol, order_id):
        if not order_id:
            return None
        for params in ({}, {"trigger": True}):
            try:
                return self.ex.fetch_order(order_id, symbol, params)
            except ccxt.BaseError:
                continue
        return None

    def ensure_protection(self, pos):
        """After a restart: re-place any stop/target order that is missing on Binance. Returns notes."""
        notes = []
        for kind, price_key in (("sl", "stop_loss"), ("tp", "take_profit")):
            o = self._order_status(pos["symbol"], pos.get(f"{kind}_order_id"))
            if not o or o.get("status") in ("canceled", "cancelled", "expired", "rejected"):
                new = self._trigger_order(pos, kind, pos[price_key])
                pos[f"{kind}_order_id"] = new.get("id")
                notes.append(f"re-placed {'stop loss' if kind == 'sl' else 'take profit'} order")
        return notes

    def _protective_fill(self, pos):
        """If an exchange stop/target already closed the position: (fill price, 'stop loss'|'take profit')."""
        for kind, label in (("sl", "stop loss"), ("tp", "take profit")):
            o = self._order_status(pos["symbol"], pos.get(f"{kind}_order_id"))
            if o and o.get("status") == "closed":
                return float(o.get("average") or o.get("price") or o.get("triggerPrice") or 0) or None, label
        return None, None

    def close(self, pos, price):
        live = self.exchange_position(pos["symbol"])
        if live is None:  # already flat on Binance: a stop/target order (or liquidation) closed it
            fill_price, which = self._protective_fill(pos)
            self.cancel_protection(pos)  # cancel the leftover sibling order
            px = fill_price or price
            pnl = _dir(pos.get("side")) * (px - pos["entry_price"]) * pos["qty"]
            fee = pos["qty"] * px * self.cfg.futures_fee_rate
            return {"qty": pos["qty"], "price": px, "proceeds": max(pos["margin"] + pnl - fee, 0.0),
                    "already_closed": which or "unknown"}
        side = "sell" if pos.get("side") != "short" else "buy"
        order = self.ex.create_order(pos["symbol"], "market", side, live["qty"], None, {"reduceOnly": True})
        self.cancel_protection(pos)
        avg = float(order.get("average") or price)
        pnl = _dir(pos.get("side")) * (avg - pos["entry_price"]) * live["qty"]
        fee = live["qty"] * avg * self.cfg.futures_fee_rate
        return {"qty": live["qty"], "price": avg, "proceeds": max(pos["margin"] + pnl - fee, 0.0),
                "order_id": order.get("id")}

    def add(self, pos, qty, price):
        sym = pos["symbol"]
        lev = int(pos.get("leverage") or self.cfg.leverage)
        amount = _round_qty(self.ex, sym, qty)
        check_order_limits(self.ex.market(sym), amount, price)
        self._prepare(sym, lev)
        order = self.ex.create_order(sym, "market", "buy" if pos.get("side") != "short" else "sell", amount)
        avg = float(order.get("average") or price)
        filled = float(order.get("filled") or amount)
        notional = filled * avg
        return {"qty": filled, "price": avg, "cost": notional / lev + notional * self.cfg.futures_fee_rate,
                "margin": notional / lev, "notional": notional, "order_id": order.get("id")}

    def resize_protection(self, pos):
        """After an add: new stop/target orders for the new quantity FIRST, then cancel the old ones."""
        old_sl, old_tp = pos.get("sl_order_id"), pos.get("tp_order_id")
        sl = self._trigger_order(pos, "sl", pos["stop_loss"])
        tp = self._trigger_order(pos, "tp", pos["take_profit"])
        self._cancel(pos["symbol"], old_sl)
        self._cancel(pos["symbol"], old_tp)
        pos["sl_order_id"], pos["tp_order_id"] = sl.get("id"), tp.get("id")

    position_value = PaperFuturesExecutor.position_value

    def apply_funding(self, pos, rate, price):
        """The exchange settles funding itself; we only track it for P&L reporting."""
        payment = _dir(pos.get("side")) * rate * pos["qty"] * price
        pos["margin"] -= payment
        pos["funding_paid"] = pos.get("funding_paid", 0.0) + payment
        return payment

    def account_summary(self):
        """Read-only snapshot for `main.py --check-exchange`."""
        bal = self.ex.fetch_balance()
        return {"usdt_free": (bal.get("free") or {}).get("USDT"), "usdt_total": (bal.get("total") or {}).get("USDT"),
                "positions": self.exchange_positions(),
                "open_orders": len(self.ex.fetch_open_orders())}


def make_executor(cfg, state, data_ex):
    if cfg.mode == "paper":
        return (PaperFuturesExecutor if cfg.is_futures else PaperExecutor)(cfg, state, data_ex)
    return (BinanceFuturesExecutor if cfg.is_futures else BinanceExecutor)(cfg)
