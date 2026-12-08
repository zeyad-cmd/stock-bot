"""
LearningBot - a trading bot that keeps a journal, learns from its mistakes,
and must prove itself with fake money before real money is unlocked.

Commands:
    python LearningBot.py backtest   # honest test: learn on old data, test on newer unseen data
    python LearningBot.py train      # learn lessons from history and save them
    python LearningBot.py run        # run the bot (paper = fake money by default)
    python LearningBot.py report     # show journal, mistakes, lessons, and live-money checklist

Stop the bot: Ctrl+C, or create an empty file named STOP in this folder.
"""

import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
MODE = "paper"             # "paper" = fake money. "live" = REAL money (locked until you graduate)
EXCHANGE_ID = "binance"    # "bybit", "okx", "kraken"... any ccxt exchange
SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"

FAST, SLOW, TREND_MA = 10, 30, 100
TREND_FILTER = False       # True = only buy when price is above its TREND_MA average

BUDGET = 100.0             # the most money the bot may ever use (per bot/coin)
TRADE_FRACTION = 0.95
FEE = 0.001                # 0.1% per trade
SLIPPAGE = 0.0005          # 0.05% worse fill price

STOP_LOSS_PCT = 0.03
MAX_DAILY_LOSS_PCT = 0.05
POLL_SECONDS = 60
BACKTEST_DAYS = 365

# --- learning settings ---
MIN_SAMPLES = 12                # trades needed in a situation before the bot trusts a lesson
BLOCK_IF_AVG_PNL_BELOW = -0.003 # lesson triggers if avg result is worse than -0.3% per trade...
BLOCK_IF_WINRATE_BELOW = 0.40   # ...AND it wins less than 40% of the time
MAX_RULES = 2                   # the bot never learns more than this many "avoid" rules
RELEARN_EVERY = 10              # re-learn after this many new closed trades
TRAIN_SPLIT = 0.6               # backtest: learn on first 60%, test on last 40%

# --- graduation gate: requirements before LIVE mode unlocks ---
MIN_PAPER_TRADES = 30
MIN_PAPER_DAYS = 14
MIN_PROFIT_FACTOR = 1.2         # total gains / total losses
MAX_PAPER_DRAWDOWN = 0.15

JOURNAL_FILE = "journal.csv"             # trades made by the running bot (paper/live)
HISTORY_FILE = "journal_history.csv"     # practice trades from historical data
RULES_FILE = "learned_rules.json"
LOG_FILE = "bot.log"
STRATEGY_FILE = "strategy.json"   # written by StrategyLab.py; if present, the bot trades it
STOP_FILE = "STOP"

WARMUP = max(SLOW, TREND_MA, 120)
FEATURES = ["rsi_zone", "trend", "volatility", "session"]
JOURNAL_COLS = ["mode", "symbol", "entry_time", "exit_time", "entry_price", "exit_price", "pnl",
                "exit_reason", "mistake", "bars_held"] + FEATURES
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger("bot")

RULES = {"avoid": []}
STRATEGY = None
TF_SECONDS = 3600


# ------------------------------------------------------------
# Exchange + data
# ------------------------------------------------------------
def make_exchange(with_keys=False):
    import ccxt  # imported here so offline tools can use the rest of the file
    params = {"enableRateLimit": True}
    if with_keys:
        params["apiKey"] = os.environ.get("API_KEY")
        params["secret"] = os.environ.get("API_SECRET")
        if not params["apiKey"] or not params["secret"]:
            sys.exit("Set API_KEY and API_SECRET environment variables for live mode.")
    ex = getattr(ccxt, EXCHANGE_ID)(params)
    ex.load_markets()
    return ex


def to_df(candles):
    df = pd.DataFrame(candles, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df


def fetch_history(ex, days):
    since = ex.milliseconds() - days * 24 * 3600 * 1000
    rows = []
    while True:
        batch = ex.fetch_ohlcv(SYMBOL, TIMEFRAME, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        new_since = batch[-1][0] + 1
        if new_since <= since or len(batch) < 1000:
            break
        since = new_since
    return to_df(rows).drop_duplicates("time").reset_index(drop=True)


def add_indicators(df):
    df = df.copy()
    df["fast"] = df["close"].rolling(FAST).mean()
    df["slow"] = df["close"].rolling(SLOW).mean()
    df["trend_ma"] = df["close"].rolling(TREND_MA).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(100)

    prev = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    atr_pct = tr.rolling(14).mean() / df["close"]
    df["vol_ratio"] = atr_pct / atr_pct.rolling(100).median()
    return df


def cross_up(df, i):
    return df["fast"].iloc[i - 1] <= df["slow"].iloc[i - 1] and df["fast"].iloc[i] > df["slow"].iloc[i]


def cross_down(df, i):
    return df["fast"].iloc[i - 1] >= df["slow"].iloc[i - 1] and df["fast"].iloc[i] < df["slow"].iloc[i]


def trend_ok(df, i):
    """Trend filter: if enabled, only allow buys while price is above its long average."""
    return (not TREND_FILTER) or df["close"].iloc[i] > df["trend_ma"].iloc[i]


def get_signals(df):
    """(entry, exit) True/False arrays for the active strategy (strategy.json, else the MA cross in the config)."""
    if STRATEGY:
        import Strategies
        return Strategies.make_signals(df, STRATEGY)
    fast, slow, tma = df["fast"].to_numpy(), df["slow"].to_numpy(), df["trend_ma"].to_numpy()
    ent = np.r_[False, (fast[:-1] <= slow[:-1]) & (fast[1:] > slow[1:])]
    ext = np.r_[False, (fast[:-1] >= slow[:-1]) & (fast[1:] < slow[1:])]
    if TREND_FILTER:
        ent = ent & (df["close"].to_numpy() > tma)
    return ent, ext


def load_strategy(path=STRATEGY_FILE):
    """Load the strategy found by StrategyLab (also sets its timeframe and stop-loss)."""
    global STRATEGY, STOP_LOSS_PCT, TIMEFRAME
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        STRATEGY = json.load(f)
    STOP_LOSS_PCT, TIMEFRAME = STRATEGY["stop"], STRATEGY["timeframe"]
    import Strategies
    log.info(f"Strategy loaded: {Strategies.describe(STRATEGY)}")
    return STRATEGY


def features(df, i):
    """Describe the market situation at the moment of a buy signal."""
    r = df.iloc[i]
    rsi = "low" if r["rsi"] < 40 else "high" if r["rsi"] > 60 else "mid"
    trend = "above" if r["close"] > r["trend_ma"] else "below"
    v = r["vol_ratio"]
    vol = "calm" if v < 0.8 else "wild" if v > 1.3 else "normal"
    h = r["time"].hour
    session = "asia" if h < 8 else "europe" if h < 16 else "us"
    return {"rsi_zone": rsi, "trend": trend, "volatility": vol, "session": session}


# ------------------------------------------------------------
# Journal + learning
# ------------------------------------------------------------
def classify_mistake(pnl, reason, bars):
    if pnl > 0:
        return "none"
    if reason in ("stop-loss", "daily loss limit"):
        return "stopped out"
    if bars <= 6:
        return "whipsaw (quick reversal)"
    return "trend faded"


def make_trade_record(open_t, exit_time, exit_price, reason, bars):
    pnl = exit_price / open_t["entry_price"] - 1 - 2 * FEE
    rec = {
        "symbol": open_t.get("symbol", SYMBOL),
        "entry_time": str(open_t["entry_time"]), "exit_time": str(exit_time),
        "entry_price": round(open_t["entry_price"], 4), "exit_price": round(exit_price, 4),
        "pnl": pnl, "exit_reason": reason, "bars_held": int(bars),
        "mistake": classify_mistake(pnl, reason, bars),
    }
    rec.update(open_t["features"])
    return rec


def write_journal(path, trades, mode, append=False):
    new = not os.path.exists(path) or not append
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=JOURNAL_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        for t in trades:
            w.writerow({**t, "mode": mode})


def read_journal(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=JOURNAL_COLS)
    return pd.read_csv(path)


def read_experience():
    parts = [read_journal(HISTORY_FILE), read_journal(JOURNAL_FILE)]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=JOURNAL_COLS)


def learn(trades):
    """Find market situations where the bot keeps losing and turn them into 'avoid' rules."""
    df = pd.DataFrame(trades)
    result = {"avoid": [], "based_on_trades": int(len(df)),
              "updated": datetime.now(timezone.utc).isoformat()}
    if len(df) < MIN_SAMPLES:
        return result

    candidates = []
    for feat in FEATURES:
        stats = []
        for value, g in df.groupby(feat):
            stats.append({"feature": feat, "value": value, "n": int(len(g)),
                          "win_rate": float((g["pnl"] > 0).mean()), "avg_pnl": float(g["pnl"].mean())})
        bad = [s for s in stats if s["n"] >= MIN_SAMPLES
               and s["avg_pnl"] < BLOCK_IF_AVG_PNL_BELOW and s["win_rate"] < BLOCK_IF_WINRATE_BELOW]
        if len(bad) >= len(stats):
            bad = sorted(bad, key=lambda s: s["avg_pnl"])[:-1]
        candidates += bad

    candidates.sort(key=lambda s: s["avg_pnl"])
    for s in candidates[:MAX_RULES]:
        s["lesson"] = (f"Avoid buying when {s['feature']} = {s['value']}: "
                       f"{s['n']} past trades, {s['win_rate']:.0%} won, avg {s['avg_pnl']:+.2%} per trade")
        result["avoid"].append(s)
    return result


def blocked(feats, rules):
    for r in rules.get("avoid", []):
        if feats.get(r["feature"]) == r["value"]:
            return r
    return None


def save_rules(rules):
    with open(RULES_FILE, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)


def load_rules():
    if os.path.exists(RULES_FILE):
        with open(RULES_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"avoid": []}


def relearn():
    global RULES
    RULES = learn(read_experience())
    save_rules(RULES)
    if RULES["avoid"]:
        log.info("LESSONS UPDATED:")
        for r in RULES["avoid"]:
            log.info("  - " + r["lesson"])
    else:
        log.info(f"Lessons updated: nothing to avoid yet ({RULES['based_on_trades']} trades studied).")


# ------------------------------------------------------------
# Simulation (used by backtest + train)
# ------------------------------------------------------------
def simulate(df, rules, start=0, end=None):
    end = end or len(df)
    op, lo, cl = df["open"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    ent, ext = get_signals(df)
    times = df["time"]
    cash, qty, entry = BUDGET, 0.0, 0.0
    pending, open_t = None, None
    trades, equity, skipped = [], [], 0

    for i in range(max(start, WARMUP), end):
        o, l, c = op[i], lo[i], cl[i]

        if pending and pending[0] == "buy" and qty == 0:
            price = o * (1 + SLIPPAGE)
            spend = cash * TRADE_FRACTION
            qty, cash, entry = spend * (1 - FEE) / price, cash - spend, price
            open_t = {"entry_time": times.iloc[i], "entry_price": price, "entry_i": i, "features": pending[1]}
        elif pending and pending[0] == "sell" and qty > 0:
            price = o * (1 - SLIPPAGE)
            cash += qty * price * (1 - FEE)
            trades.append(make_trade_record(open_t, times.iloc[i], price, "strategy exit", i - open_t["entry_i"]))
            qty = 0.0
        pending = None

        if qty > 0 and l <= entry * (1 - STOP_LOSS_PCT):
            price = min(o, entry * (1 - STOP_LOSS_PCT)) * (1 - SLIPPAGE)
            cash += qty * price * (1 - FEE)
            trades.append(make_trade_record(open_t, times.iloc[i], price, "stop-loss", i - open_t["entry_i"]))
            qty = 0.0

        if qty == 0 and ent[i]:
            f = features(df, i)
            if blocked(f, rules):
                skipped += 1
            else:
                pending = ("buy", f)
        elif qty > 0 and ext[i]:
            pending = ("sell", None)

        equity.append(cash + qty * c)

    return trades, equity, skipped


def summarize(trades, equity):
    eq = np.array(equity) if len(equity) else np.array([BUDGET])
    peak = np.maximum.accumulate(eq)
    pnls = [t["pnl"] for t in trades]
    gains = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p <= 0)
    return {
        "ret": eq[-1] / BUDGET - 1,
        "dd": float(((eq - peak) / peak).min()),
        "n": len(trades),
        "win": (sum(p > 0 for p in pnls) / len(pnls)) if pnls else 0.0,
        "pf": gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0),
    }


def show(label, m, extra=""):
    print(f"{label:<28} return {m['ret']:+7.2%} | drawdown {m['dd']:7.2%} | "
          f"trades {m['n']:3d} | win {m['win']:4.0%} | profit factor {m['pf']:.2f} {extra}")


# ------------------------------------------------------------
# Commands: backtest / train
# ------------------------------------------------------------
def backtest():
    ex = make_exchange()
    df = add_indicators(fetch_history(ex, BACKTEST_DAYS))
    split = int(len(df) * TRAIN_SPLIT)
    log.info(f"Loaded {len(df)} candles. Learning on the first {split}, testing on the rest.")

    train_trades, train_eq, _ = simulate(df, {"avoid": []}, WARMUP, split)
    rules = learn(train_trades)

    base_trades, base_eq, _ = simulate(df, {"avoid": []}, split, len(df))
    new_trades, new_eq, skipped = simulate(df, rules, split, len(df))
    hold = df["close"].iloc[-1] / df["close"].iloc[split] - 1

    print("\n================ LEARNING BACKTEST ================")
    print("STEP 1 - practice period (bot makes mistakes and takes notes)")
    show("  practice, no lessons", summarize(train_trades, train_eq))
    print("\nSTEP 2 - lessons the bot learned from that practice")
    if rules["avoid"]:
        for r in rules["avoid"]:
            print("  -", r["lesson"])
    else:
        print("  (nothing clear enough to learn - not enough repeated mistakes)")
    print("\nSTEP 3 - exam on NEW data the bot never saw")
    show("  exam, without lessons", summarize(base_trades, base_eq))
    show("  exam, WITH lessons", summarize(new_trades, new_eq), f"(skipped {skipped} signals)")
    print(f"  buy & hold same period       return {hold:+7.2%}")
    print("===================================================")

    b, n = summarize(base_trades, base_eq), summarize(new_trades, new_eq)
    if not rules["avoid"]:
        print("Verdict: no lessons were learned, so nothing to compare.")
    elif n["ret"] > b["ret"]:
        print("Verdict: the lessons helped on unseen data. Encouraging, but could still be luck - try other periods.")
    else:
        print("Verdict: the lessons did NOT help on unseen data. That means they were noise (overfitting). Good to know!")
    print()


def train():
    ex = make_exchange()
    df = add_indicators(fetch_history(ex, BACKTEST_DAYS))
    trades, eq, _ = simulate(df, {"avoid": []}, WARMUP)
    write_journal(HISTORY_FILE, trades, "history")
    log.info(f"Practiced on {len(df)} candles: {len(trades)} trades saved to {HISTORY_FILE}")
    relearn()
    show("Practice result", summarize(trades, eq))


# ------------------------------------------------------------
# Graduation gate + report
# ------------------------------------------------------------
def graduation_check(verbose=True):
    j = read_journal(JOURNAL_FILE)
    j = j[j["mode"] == "paper"] if len(j) else j
    n = len(j)
    days = 0
    if n:
        days = (pd.to_datetime(j["exit_time"], utc=True).max() - pd.to_datetime(j["entry_time"], utc=True).min()).days
    pnls = j["pnl"].astype(float).values if n else np.array([])
    gains, losses = pnls[pnls > 0].sum(), -pnls[pnls <= 0].sum()
    pf = gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0)
    avg = pnls.mean() if n else 0.0
    dd = 0.0
    if n:
        eq = np.cumprod(1 + TRADE_FRACTION * pnls)
        dd = float(((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)).min())

    checks = [
        (f"At least {MIN_PAPER_TRADES} closed paper trades", n >= MIN_PAPER_TRADES, f"{n}"),
        (f"At least {MIN_PAPER_DAYS} days of paper trading", days >= MIN_PAPER_DAYS, f"{days} days"),
        ("Positive average result per trade (after fees)", avg > 0, f"{avg:+.2%}"),
        (f"Profit factor >= {MIN_PROFIT_FACTOR}", pf >= MIN_PROFIT_FACTOR, f"{pf:.2f}"),
        (f"Max drawdown within {MAX_PAPER_DRAWDOWN:.0%}", abs(dd) <= MAX_PAPER_DRAWDOWN, f"{dd:.1%}"),
    ]
    if verbose:
        print("\nLIVE-MONEY CHECKLIST (paper trading must pass ALL):")
        for name, ok, val in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ->  {val}")
    return all(ok for _, ok, _ in checks)


def report():
    exp = read_experience()
    paper = read_journal(JOURNAL_FILE)
    print(f"\nTrades in journal: {len(paper)} from the running bot, {len(read_journal(HISTORY_FILE))} from history practice")
    if len(exp):
        exp["pnl"] = exp["pnl"].astype(float)
        print(f"Overall: win rate {(exp['pnl'] > 0).mean():.0%}, avg trade {exp['pnl'].mean():+.2%}")
        losses = exp[exp["pnl"] <= 0]
        if len(losses):
            print("\nMISTAKE TYPES (losing trades):")
            for kind, g in losses.groupby("mistake"):
                print(f"  {kind:<28} {len(g):3d} times ({len(g)/len(losses):.0%} of losses), avg {g['pnl'].mean():+.2%}")
            share = losses["mistake"].value_counts(normalize=True)
            print("\nSUGGESTIONS:")
            if share.get("stopped out", 0) > 0.5:
                print("  - Most losses are stop-outs: test a wider STOP_LOSS_PCT with the backtest command.")
            if share.get("whipsaw (quick reversal)", 0) > 0.4:
                print("  - Many quick reversals: try slower averages (FAST/SLOW) or a longer TIMEFRAME.")
            if share.get("trend faded", 0) > 0.5:
                print("  - Trades go bad slowly: consider adding an exit rule, like a trailing stop.")
        print("\nCURRENT LESSONS:")
        rules = load_rules()
        if rules["avoid"]:
            for r in rules["avoid"]:
                print("  -", r["lesson"])
        else:
            print("  (none yet)")
    graduation_check()
    print()


# ------------------------------------------------------------
# Live / paper bot
# ------------------------------------------------------------
def state_file():
    return f"state_{MODE}.json"


def load_state(path=None):
    path = path or state_file()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"cash": BUDGET, "qty": 0.0, "entry": 0.0, "open_trade": None,
            "last_signal_time": None, "day": str(datetime.now(timezone.utc).date()),
            "day_start_equity": BUDGET, "halted": False, "since_learn": 0}


def save_state(s, path=None):
    with open(path or state_file(), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


def do_buy(ex, s, price, feats):
    spend = min(s["cash"] * TRADE_FRACTION, BUDGET)
    if spend < 10:
        log.warning(f"{SYMBOL}: not enough cash to buy (spend={spend:.2f}).")
        return
    if MODE == "live":
        amount = float(ex.amount_to_precision(SYMBOL, spend / price))
        if amount <= 0:
            log.warning(f"{SYMBOL}: order amount rounded to 0.")
            return
        order = ex.create_market_buy_order(SYMBOL, amount)
        fill = float(order.get("average") or order.get("price") or price)
        filled = float(order.get("filled") or amount)
        cost = filled * fill
        s["qty"], s["cash"], s["entry"] = filled * (1 - FEE), max(0.0, s["cash"] - cost), fill
    else:
        fill = price * (1 + SLIPPAGE)
        s["qty"], s["cash"], s["entry"] = spend * (1 - FEE) / fill, max(0.0, s["cash"] - spend), fill
    s["open_trade"] = {"entry_time": datetime.now(timezone.utc).isoformat(),
                       "entry_price": fill, "features": feats, "symbol": SYMBOL}
    log.info(f"BUY  {SYMBOL} {s['qty']:.6f} @ {fill:.4f} | situation: {feats}")


def do_sell(ex, s, price, reason):
    if s["qty"] <= 0:
        return
    qty = s["qty"]
    if MODE == "live":
        amount = float(ex.amount_to_precision(SYMBOL, qty))
        if amount <= 0:
            log.warning(f"{SYMBOL}: sell amount rounded to 0.")
            return
        order = ex.create_market_sell_order(SYMBOL, amount)
        fill = float(order.get("average") or order.get("price") or price)
        sold = float(order.get("filled") or amount)
        s["cash"] += sold * fill * (1 - FEE)
    else:
        fill = price * (1 - SLIPPAGE)
        s["cash"] += qty * fill * (1 - FEE)
    s["qty"], s["entry"] = 0.0, 0.0

    ot = s["open_trade"]
    if ot:
        bars = max(1, round((datetime.now(timezone.utc) - datetime.fromisoformat(ot["entry_time"])).total_seconds() / TF_SECONDS))
        rec = make_trade_record(ot, datetime.now(timezone.utc).isoformat(), fill, reason, bars)
        write_journal(JOURNAL_FILE, [rec], MODE, append=True)
        log.info(f"SELL {SYMBOL} {qty:.6f} @ {fill:.4f} ({reason}) | result {rec['pnl']:+.2%} | mistake type: {rec['mistake']}")
        s["open_trade"] = None
        s["since_learn"] += 1
        if s["since_learn"] >= RELEARN_EVERY:
            s["since_learn"] = 0
            relearn()


def step(ex, s):
    """One check of the market for the current SYMBOL. Used by run() and by MultiBot."""
    ticker = ex.fetch_ticker(SYMBOL)
    price = float(ticker.get("last") or ticker.get("close"))
    equity = s["cash"] + s["qty"] * price

    today = str(datetime.now(timezone.utc).date())
    if today != s["day"]:
        s["day"], s["day_start_equity"], s["halted"] = today, equity, False

    if not s["halted"] and equity < s["day_start_equity"] * (1 - MAX_DAILY_LOSS_PCT):
        log.warning(f"{SYMBOL}: max daily loss hit. Closing position and halting until tomorrow.")
        do_sell(ex, s, price, "daily loss limit")
        s["halted"] = True

    if s["qty"] > 0 and price <= s["entry"] * (1 - STOP_LOSS_PCT):
        do_sell(ex, s, price, "stop-loss")

    if not s["halted"] and time.time() >= s.get("next_check", 0):
        df = add_indicators(to_df(ex.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=400)))
        if len(df) > 1:
            df = df.iloc[:-1].reset_index(drop=True)  # ignore the still-forming candle
            i = len(df) - 1
            ent, ext = get_signals(df)
            last_close_ts = df["time"].iloc[i].timestamp() + TF_SECONDS
            s["next_check"] = last_close_ts + 5
            candle_time = str(df["time"].iloc[i])
            if candle_time != s["last_signal_time"]:
                s["last_signal_time"] = candle_time
                log.info(f"{SYMBOL}: new {TIMEFRAME} candle {candle_time[:16]} closed | entry signal: {bool(ent[i])} | exit signal: {bool(ext[i])}")
                if s["qty"] == 0 and ent[i]:
                    f = features(df, i)
                    rule = blocked(f, RULES)
                    if rule:
                        log.info(f"{SYMBOL}: SKIPPED a buy signal because of a lesson: {rule['lesson']}")
                    else:
                        do_buy(ex, s, price, f)
                elif s["qty"] > 0 and ext[i]:
                    do_sell(ex, s, price, "strategy exit")

    equity = s["cash"] + s["qty"] * price
    log.info(f"{SYMBOL} price={price:.4f} | cash={s['cash']:.2f} | qty={s['qty']:.6f} | equity={equity:.2f}")
    return price, equity


def run():
    global RULES, TF_SECONDS
    load_strategy()
    if MODE == "live":
        print("\nLIVE MODE requested. Checking if the bot has earned it...")
        if not graduation_check():
            print("\nLocked. The bot hasn't proven itself with fake money yet. Keep it in paper mode.\n")
            return
        print(f"\n!!! LIVE MODE: REAL money, budget cap {BUDGET} USDT on {EXCHANGE_ID} {SYMBOL} !!!")
        if input("Type YES to continue: ").strip() != "YES":
            return

    ex = make_exchange(with_keys=(MODE == "live"))
    TF_SECONDS = ex.parse_timeframe(TIMEFRAME)
    s = load_state()
    RULES = load_rules()
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    log.info(f"Bot started | mode={MODE} | {SYMBOL} {TIMEFRAME} | lessons loaded: {len(RULES['avoid'])}")

    try:
        while True:
            if os.path.exists(STOP_FILE):
                log.info("STOP file found. Shutting down.")
                break
            step(ex, s)
            save_state(s)
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        log.info("Stopped by user (Ctrl+C).")
    except Exception as e:
        log.exception(f"Error: {e}")
    finally:
        save_state(s)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    load_strategy()
    {"backtest": backtest, "train": train, "run": run, "report": report}.get(
        cmd, lambda: print("Usage: python LearningBot.py backtest | train | run | report"))()