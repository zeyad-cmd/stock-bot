"""
Strategies.py - the strategy "library" shared by StrategyLab (research) and LearningBot (trading).

A strategy is a small dict, for example:
    {"type": "rsi_revert", "period": 14, "buy_below": 30, "exit_above": 55,
     "stop": 0.05, "trend": 100, "timeframe": "4h"}
make_signals() turns it into two True/False arrays: when to ENTER and when to EXIT.
"""
import numpy as np
import pandas as pd


def sma(x, n):
    n = max(1, int(n))
    return pd.Series(x).rolling(n).mean().to_numpy()


def rsi(c, n):
    n = max(1, int(n))
    d = pd.Series(c).diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(100).to_numpy()


def make_signals(df, st):
    c, h, l = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy()
    t = st["type"]
    if t == "ma_cross":
        f, s = sma(c, st["fast"]), sma(c, st["slow"])
        ent = np.r_[False, (f[:-1] <= s[:-1]) & (f[1:] > s[1:])]
        ext = np.r_[False, (f[:-1] >= s[:-1]) & (f[1:] < s[1:])]
    elif t == "rsi_revert":
        r = rsi(c, st["period"])
        ent, ext = r < st["buy_below"], r > st["exit_above"]
    elif t == "boll_revert":
        period = max(1, int(st["period"]))
        m = sma(c, period)
        sd = pd.Series(c).rolling(period).std().to_numpy()
        ent = c < m - st["k"] * sd
        ext = c > (m if st["exit"] == "mid" else m + st["k"] * sd)
    elif t == "donchian":
        entry_n = max(1, int(st["entry_n"]))
        exit_n = max(1, int(st["exit_n"]))
        hi = pd.Series(h).rolling(entry_n).max().shift(1).to_numpy()
        lo = pd.Series(l).rolling(exit_n).min().shift(1).to_numpy()
        ent, ext = c > hi, c < lo
    else:
        raise ValueError(f"unknown strategy type {t}")
    if st.get("trend"):
        ent = ent & (c > sma(c, st["trend"]))
    return np.asarray(ent, dtype=bool), np.asarray(ext, dtype=bool)


def describe(st):
    t = st["type"]
    core = {
        "ma_cross": f"MA cross {st.get('fast')}/{st.get('slow')}",
        "rsi_revert": f"RSI({st.get('period')}) buy<{st.get('buy_below')} exit>{st.get('exit_above')}",
        "boll_revert": f"Bollinger({st.get('period')},{st.get('k')}) exit {st.get('exit')}",
        "donchian": f"Breakout {st.get('entry_n')} / exit {st.get('exit_n')}",
    }[t]
    tr = f" + trend>{st['trend']}" if st.get("trend") else ""
    return f"{core}{tr}, stop {st.get('stop', 0):.0%}, {st.get('timeframe', '')}"