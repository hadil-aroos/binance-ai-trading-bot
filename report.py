"""Performance report on the bot's own history (state.json + decisions.jsonl). Read-only.

    python report.py                  # all modes
    python report.py --mode live      # only live trades / meetings
    python report.py --days 30        # only the last 30 days
    python report.py --no-fetch       # skip the Judge-vs-scanner check (it downloads public candles)

Part 1 - closed trades: P&L, win rate, profit factor, broken down by pair, side, exit reason, the Judge's
confidence and which side won the debate. If higher confidence does not win more often, the Judge's
confidence carries no information.

Part 2 - does the council add anything? Every meeting on a NEW scanner candidate is replayed mechanically
(the backtest's rule: stop STOP_ATR x 1h ATR, target RR after fees, from the price at the meeting) on the
real candles that followed. Then:
  - candidates the Judge TOOK vs candidates it SKIPPED, both under the same mechanical exits
  - if the skipped ones did as well as the taken ones, the five agents are not filtering usefully
Results are in R (multiples of the amount risked), so position size does not matter.
"""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config import Config


def load(cfg, mode=None, days=None):
    state, decisions = {}, []
    if os.path.exists(cfg.state_file):
        with open(cfg.state_file, encoding="utf-8") as f:
            state = json.load(f)
    if os.path.exists(cfg.decisions_file):
        with open(cfg.decisions_file, encoding="utf-8") as f:
            for line in f:
                try:
                    decisions.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    trades = state.get("trades") or []
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat() if days else None
    if mode:
        trades = [t for t in trades if t.get("mode") == mode]
        decisions = [d for d in decisions if d.get("mode") == mode]
    if since:
        trades = [t for t in trades if str(t.get("closed_at", "")) >= since]
        decisions = [d for d in decisions if str(d.get("time", "")) >= since]
    return trades, decisions


# ----------------------------------------------------------------------------- part 1: trades
def _bucket_conf(c):
    try:
        c = float(c)
    except (TypeError, ValueError):
        return "unknown"
    for lo, hi in ((0, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        if lo <= c < hi:
            return f"{lo:.1f}-{min(hi, 1):.1f}"
    return "unknown"


def _winning_side(trade, decisions):
    """The debate winner of the meeting that opened this trade (same pair, within 15 min before the open)."""
    try:
        opened = datetime.fromisoformat(trade["opened_at"])
    except (KeyError, ValueError):
        return "unknown"
    for d in reversed(decisions):
        if d.get("symbol") != trade.get("symbol") or (d.get("executed") or {}).get("action") not in ("BUY", "SHORT"):
            continue
        try:
            dt = datetime.fromisoformat(d["time"])
        except (KeyError, ValueError):
            continue
        if timedelta(0) <= opened - dt <= timedelta(minutes=15) or timedelta(0) <= dt - opened <= timedelta(minutes=2):
            return str(((d.get("council") or {}).get("judge") or {}).get("winning_side") or "unknown")
    return "unknown"


def trade_stats(trades, decisions=()):
    if not trades:
        return {"trades": 0}
    pnl = np.array([float(t.get("pnl") or 0) for t in trades])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]

    def group(fn):
        out = {}
        for t, p in zip(trades, pnl):
            g = out.setdefault(fn(t), {"trades": 0, "wins": 0, "pnl": 0.0})
            g["trades"] += 1
            g["wins"] += bool(p > 0)
            g["pnl"] = round(g["pnl"] + float(p), 4)
        for g in out.values():
            g["win_rate_pct"] = round(g["wins"] / g["trades"] * 100, 1)
        return dict(sorted(out.items(), key=lambda kv: kv[1]["pnl"]))

    return {
        "trades": len(trades), "total_pnl": round(float(pnl.sum()), 4),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 1),
        "avg_win": round(float(wins.mean()), 4) if len(wins) else None,
        "avg_loss": round(float(losses.mean()), 4) if len(losses) else None,
        "profit_factor": round(float(wins.sum() / -losses.sum()), 3) if losses.sum() < 0 else None,
        "by_symbol": group(lambda t: t.get("symbol")),
        "by_side": group(lambda t: t.get("side", "long")),
        "by_exit_reason": group(lambda t: t.get("exit_reason")),
        "by_confidence": group(lambda t: _bucket_conf(t.get("entry_confidence"))),
        "by_debate_winner": group(lambda t: _winning_side(t, decisions)),
    }


# ----------------------------------------------------------------------------- part 2: judge vs scanner
def candidate_meetings(decisions, tf):
    """Meetings on a NEW scanner candidate whose Judge actually answered: what was proposed, what was done."""
    out = []
    for d in decisions:
        row = ((d.get("scanner") or {}).get("this_pair")) or None
        if not row or d.get("type") == "scan_only":
            continue
        judge = ((d.get("council") or {}).get("judge") or {})
        if str(judge.get("reasoning", "")).startswith("Judge failed"):
            continue
        atr = (((d.get("market") or {}).get("indicators") or {}).get(tf) or {}).get("atr_pct")
        if not atr or not d.get("price"):
            continue
        action = (d.get("executed") or {}).get("action", "HOLD")
        out.append({"time": d["time"], "symbol": d.get("symbol") or row.get("symbol"),
                    "side": row.get("direction", "long"), "price": float(d["price"]), "atr_pct": float(atr),
                    "score": row.get("score"), "judge": judge.get("action"),
                    "taken": action in ("BUY", "SHORT")})
    return out


def replay_r(c, candles, stop_atr, rr, fee, max_hours=168):
    """Mechanical outcome of one candidate in R: +rr at the target, about -1 at the stop, mark-to-market
    if neither is hit within max_hours. Returns (R, 'target'|'stop'|'open') or (None, 'no data')."""
    from backtest import exit_fill
    if candles is None or not len(candles):
        return None, "no data"
    t0 = pd.Timestamp(c["time"])
    after = candles[candles.index >= t0.floor("h") + pd.Timedelta(hours=1)]
    after = after[after.index < t0 + pd.Timedelta(hours=max_hours)]
    if not len(after):
        return None, "no data"
    stop_dist = stop_atr * c["atr_pct"] / 100
    tp_dist = rr * (stop_dist + 2 * fee) + 2 * fee
    d = 1 if c["side"] == "long" else -1
    entry = c["price"]
    stop, target = entry * (1 - d * stop_dist), entry * (1 + d * tp_dist)
    risk = stop_dist + 2 * fee
    for o, h, l in zip(after["open"], after["high"], after["low"]):
        px, why = exit_fill(c["side"], o, h, l, stop, target)
        if px is not None:
            move = d * (px / entry - 1) - 2 * fee
            return round(move / risk, 3), "target" if why.startswith("take") else "stop"
    move = d * (after["close"].iloc[-1] / entry - 1) - 2 * fee
    return round(move / risk, 3), "open"


def judge_vs_scanner(cands, candles_by_symbol, stop_atr, rr, fee, max_hours=168):
    groups = {"taken": [], "skipped": []}
    for c in cands:
        r, how = replay_r(c, candles_by_symbol.get(c["symbol"]), stop_atr, rr, fee, max_hours)
        if r is None:
            continue
        groups["taken" if c["taken"] else "skipped"].append((r, how))

    def stats(rows):
        if not rows:
            return {"count": 0}
        rs = np.array([r for r, _ in rows])
        return {"count": len(rows), "avg_R": round(float(rs.mean()), 3), "total_R": round(float(rs.sum()), 3),
                "hit_target_pct": round(sum(h == "target" for _, h in rows) / len(rows) * 100, 1),
                "hit_stop_pct": round(sum(h == "stop" for _, h in rows) / len(rows) * 100, 1)}

    taken, skipped = stats(groups["taken"]), stats(groups["skipped"])
    allc = stats(groups["taken"] + groups["skipped"])
    verdict = None
    if taken["count"] >= 10 and skipped["count"] >= 10:
        diff = taken["avg_R"] - skipped["avg_R"]
        verdict = ("the council's picks did better than the ones it skipped" if diff > 0.15 else
                   "the council's picks did WORSE than the ones it skipped" if diff < -0.15 else
                   "no clear difference: the council is not filtering usefully")
    else:
        verdict = "not enough meetings yet for a verdict (need 10+ taken and 10+ skipped)"
    return {"rule": {"stop_atr": stop_atr, "rr": rr, "fee_per_side": fee, "max_hours": max_hours},
            "taken": taken, "skipped": skipped, "all_candidates": allc, "verdict": verdict}


def fetch_candles(cfg, cands, max_hours=168):
    from backtest import fetch_history
    from market_data import make_data_exchange
    ex = make_data_exchange(cfg)
    out = {}
    for sym in sorted({c["symbol"] for c in cands}):
        times = [pd.Timestamp(c["time"]) for c in cands if c["symbol"] == sym]
        since = int(min(times).floor("h").timestamp() * 1000)
        until = int((max(times) + pd.Timedelta(hours=max_hours + 2)).timestamp() * 1000)
        try:
            out[sym] = fetch_history(ex, sym, cfg.timeframe, since, until)  # no cache: fresh exact range
        except Exception as exc:
            print(f"  {sym}: candles unavailable ({type(exc).__name__})")
    return out


# ----------------------------------------------------------------------------- output
def _table(title, groups):
    print(f" {title}:")
    for k, g in groups.items():
        print(f"   {str(k)[:22]:<22} {g['trades']:>4} trades  win {g['win_rate_pct']:>5.1f}%  pnl {g['pnl']:>+10.2f}")


def print_report(ts, jv, q="USDT"):
    print("\n" + "=" * 72)
    print(" PERFORMANCE REPORT")
    print("=" * 72)
    if not ts["trades"]:
        print(" No closed trades yet.")
    else:
        print(f" Closed trades: {ts['trades']} | P&L {ts['total_pnl']:+.2f} {q} | win rate {ts['win_rate_pct']}% | "
              f"avg win {ts['avg_win']} | avg loss {ts['avg_loss']} | profit factor {ts['profit_factor']}")
        _table("By Judge confidence (should rise with confidence if it means anything)", ts["by_confidence"])
        _table("By debate winner", ts["by_debate_winner"])
        _table("By side", ts["by_side"])
        _table("By exit reason", ts["by_exit_reason"])
        _table("By pair (worst first)", dict(list(ts["by_symbol"].items())[:12]))
    if jv:
        print("-" * 72)
        r = jv["rule"]
        print(f" Does the council add value? Every new-candidate meeting replayed with stop {r['stop_atr']}x ATR,")
        print(f" target {r['rr']}R after fees, up to {r['max_hours']} h, on the candles that really followed:")
        for k in ("taken", "skipped", "all_candidates"):
            s = jv[k]
            if s["count"]:
                print(f"   {k:<15} {s['count']:>4} | avg {s['avg_R']:+.3f} R | total {s['total_R']:+.2f} R | "
                      f"target {s['hit_target_pct']}% stop {s['hit_stop_pct']}%")
            else:
                print(f"   {k:<15}    0")
        print(f" Verdict: {jv['verdict']}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("paper", "testnet", "live"))
    ap.add_argument("--days", type=int)
    ap.add_argument("--no-fetch", action="store_true", help="skip the Judge-vs-scanner replay (no downloads)")
    ap.add_argument("--stop-atr", type=float, help="replay stop in ATRs (default MIN_STOP_ATR)")
    ap.add_argument("--rr", type=float, help="replay target in R after fees (default MIN_REWARD_RISK + 0.5)")
    ap.add_argument("--json", help="also write the report to this JSON file")
    ap.add_argument("--strategy", choices=("council", "breakout"), help="which bot to report on (default STRATEGY)")
    args = ap.parse_args()
    cfg = Config().use_strategy(args.strategy)
    trades, decisions = load(cfg, args.mode, args.days)
    ts = trade_stats(trades, decisions)
    jv = None
    if not args.no_fetch:
        cands = candidate_meetings(decisions, cfg.timeframe)
        if cands:
            print(f"Replaying {len(cands)} council meetings on new candidates (downloading public candles)...")
            candles = fetch_candles(cfg, cands)
            jv = judge_vs_scanner(cands, candles, args.stop_atr or cfg.min_stop_atr,
                                  args.rr or cfg.min_reward_risk + 0.5, cfg.trade_fee_rate)
    print_report(ts, jv, cfg.quote_asset)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"trades": ts, "judge_vs_scanner": jv}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
