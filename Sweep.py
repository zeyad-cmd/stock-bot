"""
Sweep.py - automatically tests many strategy settings and ranks them honestly.

Run:  python Sweep.py

How it avoids fooling you:
  The history of each timeframe is cut into 3 periods:
     A (first 50%)  - setting must work here...
     B (next 25%)   - ...AND here (this is how settings are ranked)
     C (last 25%)   - a FINAL EXAM nobody was ranked on. Only looked at after ranking.
  If the top-ranked settings also do well on C, that's a good sign.
  If they don't, the ranking was luck.

Needs LearningBot.py in the same folder. Downloaded data is cached in data_*.csv
(delete those files to download fresh data).
"""

import itertools
import os

import numpy as np
import pandas as pd

import LearningBot as B

# ---------------- what to test (edit freely) ----------------
TIMEFRAMES = {"1h": 365, "4h": 1095, "1d": 1460}   # timeframe -> days of history
MA_PAIRS = [(10, 30), (20, 50), (20, 100), (50, 200)]
STOPS = [0.03, 0.05, 0.10]
TREND_FILTERS = [False, True]
MIN_TRADES = 4          # a period with fewer trades than this is not trusted
TOP_N = 5
# -------------------------------------------------------------

NO_RULES = {"avoid": []}
_exchange = None


def get_data(tf):
    global _exchange
    path = f"data_{tf}.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df
    if _exchange is None:
        _exchange = B.make_exchange()
    B.TIMEFRAME = tf
    print(f"Downloading {TIMEFRAMES[tf]} days of {tf} candles...")
    df = B.fetch_history(_exchange, TIMEFRAMES[tf])
    df.to_csv(path, index=False)
    return df


def run_period(df, start, end):
    trades, eq, _ = B.simulate(df, NO_RULES, start, end)
    m = B.summarize(trades, eq)
    hold = df["close"].iloc[end - 1] / df["open"].iloc[start] - 1
    return m, hold


def score(a, b):
    """Higher = better. Must be good in BOTH periods A and B (the weaker one counts)."""
    if a["n"] < MIN_TRADES or b["n"] < MIN_TRADES:
        return np.nan
    f = lambda m: m["ret"] / max(abs(m["dd"]), 0.05)    # return per unit of pain
    return min(f(a), f(b))


def sweep():
    rows = []
    total = len(TIMEFRAMES) * len(MA_PAIRS) * len(STOPS) * len(TREND_FILTERS)
    print(f"Testing {total} combinations...\n")

    for tf in TIMEFRAMES:
        raw = get_data(tf)
        for fast, slow in MA_PAIRS:
            B.TIMEFRAME, B.FAST, B.SLOW = tf, fast, slow
            B.WARMUP = max(slow, B.TREND_MA, 120)
            df = B.add_indicators(raw)
            n, w = len(df), B.WARMUP
            if n - w < 200:
                print(f"  skipping {tf} {fast}/{slow}: not enough data")
                continue
            span = n - w
            a_end, b_end = w + int(span * 0.50), w + int(span * 0.75)

            for stop, tfilt in itertools.product(STOPS, TREND_FILTERS):
                B.STOP_LOSS_PCT, B.TREND_FILTER = stop, tfilt
                A, _ = run_period(df, w, a_end)
                Bm, _ = run_period(df, a_end, b_end)
                C, hold_c = run_period(df, b_end, n)
                rows.append({
                    "timeframe": tf, "fast": fast, "slow": slow, "stop": stop, "trend_filter": tfilt,
                    "A_ret": A["ret"], "A_dd": A["dd"], "A_n": A["n"],
                    "B_ret": Bm["ret"], "B_dd": Bm["dd"], "B_n": Bm["n"],
                    "C_ret": C["ret"], "C_dd": C["dd"], "C_n": C["n"], "C_hold": hold_c,
                    "score": score(A, Bm),
                })
            print(f"  done {tf} MA {fast}/{slow}")

    res = pd.DataFrame(rows)
    res.to_csv("sweep_results.csv", index=False)
    valid = res.dropna(subset=["score"])
    ranked = valid[(valid["A_ret"] > 0) & (valid["B_ret"] > 0)].sort_values("score", ascending=False)

    print("\n==================== SWEEP RESULTS ====================")
    print(f"Combinations tested: {len(res)} | enough trades: {len(valid)} | profitable in BOTH A and B: {len(ranked)}")

    if ranked.empty:
        print("\nNo setting was profitable in both periods. That's an honest result:")
        print("this strategy family has no reliable edge on this coin/history.")
        print("Full table saved to sweep_results.csv\n")
        return

    top = ranked.head(TOP_N)
    print(f"\nTOP {len(top)} (ranked on periods A+B only; C is the untouched final exam)\n")
    hdr = f"{'#':<2} {'tf':<3} {'MA':<7} {'stop':<5} {'trendF':<6} | {'A ret':>7} {'B ret':>7} | {'C ret':>7} {'C dd':>7} {'C n':>4} {'C hold':>7}"
    print(hdr)
    print("-" * len(hdr))
    for k, (_, r) in enumerate(top.iterrows(), 1):
        print(f"{k:<2} {r.timeframe:<3} {int(r.fast)}/{int(r.slow):<4} {r.stop:<5.0%} {str(r.trend_filter):<6} | "
              f"{r.A_ret:>+7.1%} {r.B_ret:>+7.1%} | {r.C_ret:>+7.1%} {r.C_dd:>7.1%} {int(r.C_n):>4} {r.C_hold:>+7.1%}")

    print("\nREALITY CHECK")
    print(f"  Average final-exam (C) return of the TOP picks : {top['C_ret'].mean():+.1%}")
    print(f"  Average final-exam (C) return of ALL settings  : {valid['C_ret'].mean():+.1%}")
    print(f"  Average buy & hold in the same final period    : {valid['C_hold'].mean():+.1%}")
    passed = top[(top["C_ret"] > 0) & (top["C_n"] >= MIN_TRADES)]
    print(f"  Top picks that were ALSO profitable in the exam: {len(passed)} of {len(top)}")

    if passed.empty:
        print("\nVerdict: nothing held up on unseen data. Don't trust any of these yet.")
    else:
        best = passed.iloc[0]
        print("\nVerdict: the best setting that held up on unseen data:")
        print(f"  TIMEFRAME = \"{best.timeframe}\"")
        print(f"  FAST, SLOW, TREND_MA = {int(best.fast)}, {int(best.slow)}, 100")
        print(f"  STOP_LOSS_PCT = {best.stop}")
        print(f"  TREND_FILTER = {best.trend_filter}")
        print("  -> put these in the CONFIG at the top of LearningBot.py, then paper trade it.")
        print("  Caution: you tested many combinations, so even this one may be partly luck.")
        print("  Only the weeks of paper trading can confirm it.")
    print("Full table saved to sweep_results.csv\n")


if __name__ == "__main__":
    sweep()
