"""
StrategyLab.py - automatically invents and tests lots of trading strategies,
keeps only the ones that survive honest tests, and saves the best as strategy.json
(the bot then trades it automatically).

Run:  python StrategyLab.py          (first run downloads data for every coin - a few minutes)

How it avoids fooling you
  1. Each coin's history is split: A (first 50%), B (next 25%), C (last 25% = final exam).
  2. A strategy is only kept if it is profitable in BOTH A and B, with profit factor >= MIN_PF,
     on at least MIN_COINS different coins (same settings everywhere - hard to get by luck).
  3. C is never used to pick anything. It only reports how the survivors did on unseen data.
  4. Ranking: "safety" = most return per unit of drawdown among survivors. The loss rate
     (% of losing trades) is shown for every strategy. (Win rate alone is a trap: you can win
     90% of trades and still lose money.)
"""
import json
import os
import time
from collections import namedtuple
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import LearningBot as B
import Strategies as S

# ---------------- settings (edit freely) ----------------
COINS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"]
TIMEFRAMES = {"4h": 1095, "1d": 1460}      # timeframe -> days of history  (add "1h": 365 to test it too)
N_CANDIDATES = 1500                        # how many random strategies to try
SEED = 42
MIN_TRADES = 5                             # per period, per coin
MIN_COINS = 3                              # must pass on at least this many coins
MIN_PF = 1.2                               # profit factor (gains / losses) in both A and B
RANK_BY = "safety"                         # "safety" | "low_drawdown" | "low_loss_rate"
TOP_N = 8
# ---------------------------------------------------------
WARM = 210
FRAC, FEE, SLIP = B.TRADE_FRACTION, B.FEE, B.SLIPPAGE
M = namedtuple("M", "n win pf ret dd")


# ---------- data ----------
def get_data():
    ex, data = None, {}
    orig_sym, orig_tf = B.SYMBOL, B.TIMEFRAME
    try:
        for coin in COINS:
            for tf, days in TIMEFRAMES.items():
                path = f"data_{coin.split('/')[0]}_{tf}.csv"
                if os.path.exists(path):
                    df = pd.read_csv(path)
                    df["time"] = pd.to_datetime(df["time"], utc=True)
                else:
                    try:
                        ex = ex or B.make_exchange()
                        B.SYMBOL, B.TIMEFRAME = coin, tf
                        print(f"Downloading {days} days of {coin} {tf}...")
                        df = B.fetch_history(ex, days)
                        df.to_csv(path, index=False)
                    except Exception as e:
                        print(f"  skipping {coin} {tf}: {e}")
                        continue
                if len(df) > WARM + 300:
                    data[(coin, tf)] = df
    finally:
        B.SYMBOL, B.TIMEFRAME = orig_sym, orig_tf
    return data


# ---------- fast trade engine ----------
def run_trades(o, l, c, ent, ext, stop, start, end):
    """Long-only. Signal at a candle's close -> fill at the NEXT open. Same rules as LearningBot.simulate."""
    ent_i = np.flatnonzero(ent[start:end]) + start
    ext_i = np.flatnonzero(ext[start:end]) + start
    pnls, maes, search = [], [], start
    while True:
        p = np.searchsorted(ent_i, search)
        if p >= len(ent_i):
            break
        f = ent_i[p] + 1
        if f >= end:
            break
        entry = o[f] * (1 + SLIP)
        lvl = entry * (1 - stop)
        hit = l[f:end] <= lvl
        s = f + int(np.argmax(hit)) if hit.any() else None
        q = np.searchsorted(ext_i, f)
        j = int(ext_i[q]) if q < len(ext_i) else None
        if s is not None and (j is None or s <= j):
            px, last, flat = min(o[s], lvl) * (1 - SLIP), s, s
        elif j is not None and j + 1 < end:
            px, last, flat = o[j + 1] * (1 - SLIP), j, j + 1
        else:
            px, last, flat = c[end - 1] * (1 - SLIP), end - 1, end - 1
        pnls.append(px / entry - 1 - 2 * FEE)
        maes.append(l[f:last + 1].min() / entry - 1)
        search = flat
    return pnls, maes


def metrics(pnls, maes):
    if not pnls:
        return M(0, 0.0, 0.0, 0.0, 0.0)
    eq = peak = 1.0
    dd = 0.0
    for p, m in zip(pnls, maes):
        dd = max(dd, 1 - eq * (1 + FRAC * m) / peak)
        eq *= 1 + FRAC * p
        peak = max(peak, eq)
        dd = max(dd, 1 - eq / peak)
    gains = sum(x for x in pnls if x > 0)
    losses = -sum(x for x in pnls if x <= 0)
    pf = min(gains / losses, 10.0) if losses > 0 else (10.0 if gains > 0 else 0.0)
    return M(len(pnls), sum(x > 0 for x in pnls) / len(pnls), pf, eq - 1, dd)


# ---------- strategy search space ----------
def random_candidate(rng):
    t = rng.choice(["ma_cross", "rsi_revert", "boll_revert", "donchian"])
    st = {"type": str(t), "timeframe": str(rng.choice(list(TIMEFRAMES))),
          "stop": float(rng.choice([0.02, 0.03, 0.05, 0.08, 0.12])),
          "trend": int(rng.choice([0, 50, 100, 200]))}
    if t == "ma_cross":
        st["fast"] = int(rng.choice([5, 8, 10, 13, 20, 30]))
        st["slow"] = int(rng.choice([20, 30, 40, 50, 80, 100, 150, 200]))
        if st["fast"] >= st["slow"]:
            st["fast"] = max(2, st["slow"] // 3)
    elif t == "rsi_revert":
        st.update(period=int(rng.choice([7, 10, 14, 21])), buy_below=int(rng.choice([20, 25, 30, 35])),
                  exit_above=int(rng.choice([50, 55, 60, 65, 70])))
    elif t == "boll_revert":
        st.update(period=int(rng.choice([14, 20, 30])), k=float(rng.choice([1.5, 2.0, 2.5])),
                  exit=str(rng.choice(["mid", "upper"])))
    else:
        st.update(entry_n=int(rng.choice([10, 20, 30, 55, 80])), exit_n=int(rng.choice([5, 10, 20, 30])))
    return st


def evaluate(st, data, bounds):
    tf, res = st["timeframe"], {}
    for coin in COINS:
        df = data.get((coin, tf))
        if df is None:
            continue
        ent, ext = S.make_signals(df, st)
        o, l, c = df["open"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        res[coin] = [metrics(*run_trades(o, l, c, ent, ext, st["stop"], a, b)) for a, b in bounds[(coin, tf)]]
    return res


def aggregate(res):
    ok = [k for k, (a, b, _) in res.items()
          if a.n >= MIN_TRADES and b.n >= MIN_TRADES and a.ret > 0 and b.ret > 0 and min(a.pf, b.pf) >= MIN_PF]
    if len(ok) < MIN_COINS:
        return None
    med = lambda f: float(np.median([f(res[k]) for k in ok]))
    return {
        "coins_ok": len(ok), "coins": ",".join(k.split("/")[0] for k in ok),
        "dd": med(lambda r: max(abs(r[0].dd), abs(r[1].dd))),
        "loss_rate": med(lambda r: 1 - (r[0].win + r[1].win) / 2),
        "pf": med(lambda r: min(r[0].pf, r[1].pf)),
        "safety": med(lambda r: min(r[0].ret / max(r[0].dd, .05), r[1].ret / max(r[1].dd, .05))),
    }


def exam(res, data, st, bounds):
    """Final exam C (reporting only - never used to pick)."""
    allc = list(res.values())
    hold = []
    for coin in res:
        a, b = bounds[(coin, st["timeframe"])][2]
        df = data[(coin, st["timeframe"])]
        hold.append(df["close"].iloc[b - 1] / df["open"].iloc[a] - 1)
    cs = [r[2] for r in allc]
    return {"C_coins_profit": sum(m.ret > 0 for m in cs), "C_coins": len(cs),
            "C_ret": float(np.median([m.ret for m in cs])), "C_dd": float(np.median([m.dd for m in cs])),
            "C_loss_rate": float(np.median([1 - m.win if m.n else 1 for m in cs])),
            "C_trades": float(np.median([m.n for m in cs])), "C_hold": float(np.median(hold))}


def main():
    t0 = time.time()
    data = get_data()
    if not data:
        print("No data could be downloaded. Check your connection / exchange setting.")
        return
    bounds = {}
    for k, df in data.items():
        span = len(df) - WARM
        bounds[k] = [(WARM, WARM + span // 2), (WARM + span // 2, WARM + span * 3 // 4), (WARM + span * 3 // 4, len(df))]

    rng = np.random.default_rng(SEED)
    seen, rows = set(), []
    print(f"\nTesting {N_CANDIDATES} strategies on {len({k[0] for k in data})} coins...\n")
    for n in range(N_CANDIDATES):
        st = random_candidate(rng)
        key = json.dumps(st, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        res = evaluate(st, data, bounds)
        agg = aggregate(res)
        if agg:
            rows.append({"st": st, **agg, **exam(res, data, st, bounds)})
        if (n + 1) % 300 == 0:
            print(f"  {n + 1}/{N_CANDIDATES} tested, {len(rows)} survivors so far")

    print(f"\n==================== STRATEGY LAB RESULTS ({time.time() - t0:.0f}s) ====================")
    print(f"Strategies tested: {len(seen)} | survived the gates (profit in A and B on >= {MIN_COINS} coins): {len(rows)}")
    if not rows:
        print("\nNothing survived. Honest answer: none of these simple strategies shows a reliable edge.")
        print("Try loosening MIN_COINS / MIN_PF, adding more coins/timeframes, or more N_CANDIDATES.\n")
        return

    key = {"safety": lambda r: -r["safety"], "low_drawdown": lambda r: r["dd"], "low_loss_rate": lambda r: r["loss_rate"]}[RANK_BY]
    rows.sort(key=key)
    pd.DataFrame([{**{k: v for k, v in r.items() if k != "st"}, "strategy": S.describe(r["st"]), **r["st"]} for r in rows]).to_csv("strategy_results.csv", index=False)

    print(f"\nTOP {min(TOP_N, len(rows))} (ranked by {RANK_BY} on periods A+B). Left = what they were picked on, right = the final exam C.\n")
    h = f"{'#':<2} {'strategy':<46} {'coins':>5} {'loss%':>6} {'maxDD':>6} {'PF':>5} | {'C ok':>5} {'C ret':>7} {'C dd':>6} {'C loss%':>7} {'hold':>7}"
    print(h + "\n" + "-" * len(h))
    for i, r in enumerate(rows[:TOP_N], 1):
        print(f"{i:<2} {S.describe(r['st'])[:46]:<46} {r['coins_ok']:>5} {r['loss_rate']:>6.0%} {r['dd']:>6.0%} {r['pf']:>5.2f} | "
              f"{r['C_coins_profit']}/{r['C_coins']:<3} {r['C_ret']:>+7.1%} {r['C_dd']:>6.0%} {r['C_loss_rate']:>7.0%} {r['C_hold']:>+7.1%}")

    good = [r for r in rows if r["C_coins_profit"] * 2 > r["C_coins"] and r["C_ret"] > 0]
    top = rows[:TOP_N]
    print("\nREALITY CHECK (is the ranking real, or luck?)")
    print(f"  Survivors profitable in the exam on most coins : {len(good)} of {len(rows)}")
    print(f"  Median exam return of the TOP picks             : {np.median([r['C_ret'] for r in top]):+.1%}")
    print(f"  Median exam return of ALL survivors             : {np.median([r['C_ret'] for r in rows]):+.1%}")
    print(f"  Median buy & hold in the exam period            : {np.median([r['C_hold'] for r in rows]):+.1%}")

    best = next((r for r in rows if r in good), None)
    if not best:
        print("\nVerdict: no survivor held up on unseen data. Don't trade any of these. strategy.json NOT written.\n")
        return
    out = {**best["st"], "found": datetime.now(timezone.utc).isoformat(), "description": S.describe(best["st"]),
           "exam": {k: best[k] for k in best if k.startswith("C_")}}
    with open("strategy.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nVerdict: best strategy that ALSO held up on unseen data:\n  {S.describe(best['st'])}")
    print("  Saved to strategy.json - MultiBot / LearningBot will trade it automatically.")
    print("  Caution: thousands of strategies were tried, so some luck survives. Weeks of paper trading decide.")
    print("  Full list: strategy_results.csv\n")


if __name__ == "__main__":
    main()