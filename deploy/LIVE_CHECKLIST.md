# From paper to testnet to real money

You run every step here yourself: the keys are yours and real orders are yours. Do not skip testnet.
Commands are shown for the VPS (`.venv/bin/python`); on Windows use `.venv\Scripts\python`.

## What protects a live futures position

| Layer | What it does |
|---|---|
| Risk manager | refuses trades that break the limits in `.env` (size, stop distance, R:R, leverage, daily loss, ...) |
| Order-size rules | checks Binance's minimum quantity / order value / step size before anything is sent |
| **Stop + target orders on Binance** | placed right after every entry (reduce-only, triggered on mark price). They work even if the bot or server is down |
| Fail-safe | if those two orders cannot be placed, the bot closes the position immediately |
| Exit watcher | every 30 s: notices positions Binance closed (stop/target/liquidation) and records them; also enforces stops itself as a backup |
| Startup check | compares `state.json` with Binance: records positions closed while the bot was down, fixes quantities, re-places missing stop/target orders, and never touches positions the bot did not open |
| Telegram | messages you on every trade, stop, error and startup problem |

Spot works the same way with one **OCO** sell order per position (stop-loss leg + take-profit leg; when one
fills Binance cancels the other), on by default (`SPOT_EXCHANGE_STOPS=true`). One difference from futures: an
OCO locks the coins, so moving a stop means cancel-then-place, leaving a moment without an order on Binance.
If the new order is refused the old one is put back; if that fails too, the bot enforces the stop itself and
retries the order every 30 s. On Spot Testnet the app shows **one OCO** with two legs instead of two orders.

---

## 1. Telegram alerts (5 minutes)

1. In Telegram, open **@BotFather**, send `/newbot`, pick a name. It replies with a token like `123456:ABC...`.
2. Put it in `.env`: `TELEGRAM_BOT_TOKEN=123456:ABC...`
3. Open your new bot in Telegram and send it any message (e.g. "hi").
4. Get your chat id and put it in `.env`:
   ```bash
   .venv/bin/python main.py --telegram-chat-id
   ```
5. Test:
   ```bash
   .venv/bin/python main.py --test-notify
   ```
6. On the VPS: `bash deploy/botctl.sh restart`.

## 2. Testnet: real orders, fake money (1-2 weeks)

`MODE=testnet` with `MARKET_TYPE=futures` uses **Binance Demo Trading** (futures with demo funds).

1. On binance.com open **Demo Trading** (in the account menu), then its **API Management**, and create an API key.
   These demo keys only work on demo trading. They are not your real-account keys.
2. In `.env`: `MODE=testnet`, `BINANCE_API_KEY=...`, `BINANCE_API_SECRET=...` (keep `LEVERAGE` as you like).
3. Read-only check (balance, positions, open orders):
   ```bash
   .venv/bin/python main.py --mode testnet --check-exchange
   ```
4. Start fresh state for testnet: `mv state.json state-paper.json; mv decisions.jsonl decisions-paper.jsonl`
5. Start the bot (`bash deploy/botctl.sh restart` on the VPS) and **watch the first trades**:
   - [ ] after an entry, the Binance demo app shows the position **and two open orders** (stop + target)
         with the same prices as the dashboard
   - [ ] Telegram says "Opened ..." with the reason
   - [ ] when a stop or target fills, the bot records it within ~30 s (`stop loss hit` / `take profit hit`)
         and the other order disappears
   - [ ] a Judge `ADJUST_STOP` moves the stop order on Binance (new one appears, old one is cancelled)
   - [ ] **stop the bot** (`bash deploy/botctl.sh stop`) with a position open: the stop/target orders stay on
         Binance. Start it again: Telegram's startup check reports no problems
   - [ ] while the bot is stopped, cancel one stop order by hand in the app, then start the bot: it reports
         "re-placed stop loss order" and the order is back
   - [ ] open a small position by hand on a pair the bot does not hold: the startup check says it is left
         alone, and the bot never trades that pair
6. Run it for at least 1-2 weeks. Compare results with paper. Fix anything odd **before** step 3.

## 3. Live: real money (start small)

1. Create a **new** API key on your real account (API Management):
   - [x] Enable Reading, [x] Enable Futures
   - [ ] **Withdrawals: OFF** (never enable)
   - [x] **Restrict access to trusted IPs only** -> your VPS IP address
2. Move only a **small amount** into the USDT-M futures wallet (e.g. $50-100).
3. Lower the risk for the first weeks in `.env`:
   ```
   LEVERAGE=3
   MAX_LEVERAGE=3
   MAX_POSITION_PCT=0.10
   MAX_TOTAL_EXPOSURE_PCT=0.30
   ```
4. Switch on live mode in `.env` (the bot refuses real money without the second line):
   ```
   MODE=live
   CONFIRM_LIVE=I_UNDERSTAND_THE_RISKS
   ```
5. Check, then start:
   ```bash
   .venv/bin/python main.py --check-exchange
   bash deploy/botctl.sh restart
   ```
6. Watch the first live trades the same way as on testnet. Raise size or leverage only after weeks of
   results you are happy with.

## Stopping

- `bash deploy/botctl.sh stop` stops new trades. **Open positions keep their stop/target orders on Binance.**
- To be completely out: close the positions (and cancel leftover orders) in the Binance app.
- Emergency from your phone: close the position in the Binance app. At its next check the bot sees it is gone
  and records it (`closed on exchange`).

## Known limits

- Funding is tracked from the live rate at settlement time, so reported funding is close to, but not exactly,
  what Binance charged. Binance's own figures are the truth.
- A very fast move can fill a stop below its price (slippage), and in extreme markets Binance may
  auto-deleverage positions. Leverage makes both hurt more.
- LLM agents are not a proven edge. Most leveraged traders lose money. Only trade what you can afford to lose.
