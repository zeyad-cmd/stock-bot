"""
Beginner trading bot: moving-average crossover (long-only, spot).

Usage:
    python bot.py backtest     # test the strategy on past data
    python bot.py run          # run the bot (paper mode by default)

STOP THE BOT: press Ctrl+C, or create an empty file named STOP in this folder.
"""

import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

try:
    import ccxt
except ImportError:
    ccxt = None

import numpy as np
import pandas as pd

# ============================================================
# CONFIG - change these to experiment
# ============================================================
MODE = "paper"            # "paper" = fake money (SAFE).  "live" = REAL money.
EXCHANGE_ID = "binance"   # any ccxt exchange: "bybit", "kraken", "okx", ...
SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"          # "5m", "15m", "1h", "4h", "1d"

FAST = 10                 # fast moving average length
SLOW = 30                 # slow moving average length

BUDGET = 100.0            # max money (in USDT) the bot is ever allowed to use
TRADE_FRACTION = 0.95     # fraction of cash used per buy
FEE = 0.001               # 0.1% per trade (typical exchange fee)
SLIPPAGE = 0.0005         # 0.05% assumed worse price on fills (paper/backtest)

STOP_LOSS_PCT = 0.03      # sell if price falls 3% below entry
MAX_DAILY_LOSS_PCT = 0.05 # if account drops 5% in one day: close position and halt

POLL_SECONDS = 60         # how often the bot checks the market
BACKTEST_DAYS = 180       # how much history to backtest on

STATE_FILE = "state.json"
TRADES_FILE = "trades.csv"
LOG_FILE = "bot.log"
STOP_FILE = "STOP"        # create this file to stop the bot safely
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger("bot")


# ------------------------------------------------------------
# Exchange + data
# ------------------------------------------------------------
def make_exchange(with_keys=False):
    cls = getattr(ccxt, EXCHANGE_ID)
    params = {"enableRateLimit": True}
    if with_keys:
        params["apiKey"] = os.environ.get("API_KEY")
        params["secret"] = os.environ.get("API_SECRET")
        if not params["apiKey"] or not params["secret"]:
            sys.exit("Set API_KEY and API_SECRET environment variables for live mode.")
    ex = cls(params)
    ex.load_markets()
    return ex


def to_df(candles):
    df = pd.DataFrame(candles, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df


def fetch_history(ex, days):
    """Download many candles by paging through the exchange's history."""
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
    df = to_df(rows).drop_duplicates("time").reset_index(drop=True)
    return df


def add_indicators(df):
    df["fast"] = df["close"].rolling(FAST).mean()
    df["slow"] = df["close"].rolling(SLOW).mean()
    return df


def cross_up(df, i):
    return df["fast"].iloc[i - 1] <= df["slow"].iloc[i - 1] and df["fast"].iloc[i] > df["slow"].iloc[i]


def cross_down(df, i):
    return df["fast"].iloc[i - 1] >= df["slow"].iloc[i - 1] and df["fast"].iloc[i] < df["slow"].iloc[i]


# ------------------------------------------------------------
# Backtest
# ------------------------------------------------------------
def backtest():
    ex = make_exchange()
    df = add_indicators(fetch_history(ex, BACKTEST_DAYS))
    log.info(f"Loaded {len(df)} candles ({df['time'].iloc[0]} -> {df['time'].iloc[-1]})")

    cash, qty, entry = BUDGET, 0.0, 0.0
    pending = None
    trades, equity = [], []

    for i in range(SLOW + 1, len(df)):
        o, l, c = df["open"].iloc[i], df["low"].iloc[i], df["close"].iloc[i]

        # 1) execute the order decided on the previous candle (fills at this open)
        if pending == "buy" and qty == 0:
            price = o * (1 + SLIPPAGE)
            spend = cash * TRADE_FRACTION
            qty = spend * (1 - FEE) / price
            cash -= spend
            entry = price
        elif pending == "sell" and qty > 0:
            price = o * (1 - SLIPPAGE)
            cash += qty * price * (1 - FEE)
            trades.append(price / entry - 1 - 2 * FEE)
            qty = 0.0
        pending = None

        # 2) stop-loss check inside this candle
        if qty > 0 and l <= entry * (1 - STOP_LOSS_PCT):
            price = min(o, entry * (1 - STOP_LOSS_PCT))
            cash += qty * price * (1 - FEE)
            trades.append(price / entry - 1 - 2 * FEE)
            qty = 0.0

        # 3) decide for next candle using this candle's close
        if qty == 0 and cross_up(df, i):
            pending = "buy"
        elif qty > 0 and cross_down(df, i):
            pending = "sell"

        equity.append(cash + qty * c)

    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    max_dd = ((equity - peak) / peak).min()
    first_close = df["close"].iloc[SLOW + 1]
    hold = df["close"].iloc[-1] / first_close - 1
    wins = [t for t in trades if t > 0]

    print("\n========== BACKTEST RESULTS ==========")
    print(f"Symbol / timeframe : {SYMBOL} / {TIMEFRAME}")
    print(f"Strategy           : MA {FAST}/{SLOW}, stop-loss {STOP_LOSS_PCT:.0%}")
    print(f"Start -> End equity: {BUDGET:.2f} -> {equity[-1]:.2f}")
    print(f"Strategy return    : {equity[-1] / BUDGET - 1:+.2%}")
    print(f"Buy & hold return  : {hold:+.2%}")
    print(f"Max drawdown       : {max_dd:.2%}")
    print(f"Number of trades   : {len(trades)}")
    print(f"Win rate           : {len(wins) / len(trades):.0%}" if trades else "Win rate           : n/a")
    print("======================================")
    print("Tip: if it beats buy & hold by a lot, be suspicious. Test other periods.\n")


# ------------------------------------------------------------
# State + logging helpers
# ------------------------------------------------------------
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {
        "cash": BUDGET, "qty": 0.0, "entry": 0.0,
        "last_signal_time": None,
        "day": str(datetime.now(timezone.utc).date()),
        "day_start_equity": BUDGET,
        "halted": False,
    }


def save_state(s):
    with open(STATE_FILE, "w") as f:
        json.dump(s, f, indent=2)


def log_trade(side, price, qty, reason, equity):
    new = not os.path.exists(TRADES_FILE)
    with open(TRADES_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "mode", "side", "price", "qty", "reason", "equity_after"])
        w.writerow([datetime.now(timezone.utc).isoformat(), MODE, side, round(price, 2),
                    round(qty, 8), reason, round(equity, 2)])


# ------------------------------------------------------------
# Order execution (paper or live)
# ------------------------------------------------------------
def buy(ex, s, price, reason):
    spend = s["cash"] * TRADE_FRACTION
    if spend < 10:
        log.warning("Not enough cash to buy.")
        return
    if MODE == "live":
        amount = float(ex.amount_to_precision(SYMBOL, spend / price))
        order = ex.create_market_buy_order(SYMBOL, amount)
        fill = order.get("average") or price
        filled = order.get("filled") or amount
        s["qty"] = filled * (1 - FEE)       # fee usually taken from the coin bought
        s["cash"] -= filled * fill
        s["entry"] = fill
    else:
        fill = price * (1 + SLIPPAGE)
        s["qty"] = spend * (1 - FEE) / fill
        s["cash"] -= spend
        s["entry"] = fill
    equity = s["cash"] + s["qty"] * price
    log.info(f"BUY  {s['qty']:.6f} @ {s['entry']:.2f} ({reason})")
    log_trade("buy", s["entry"], s["qty"], reason, equity)


def sell(ex, s, price, reason):
    if s["qty"] <= 0:
        return
    qty = s["qty"]
    if MODE == "live":
        amount = float(ex.amount_to_precision(SYMBOL, qty))
        order = ex.create_market_sell_order(SYMBOL, amount)
        fill = order.get("average") or price
        s["cash"] += amount * fill * (1 - FEE)
    else:
        fill = price * (1 - SLIPPAGE)
        s["cash"] += qty * fill * (1 - FEE)
    pnl = fill / s["entry"] - 1
    s["qty"], s["entry"] = 0.0, 0.0
    log.info(f"SELL {qty:.6f} @ {fill:.2f} ({reason}) trade P&L ~{pnl:+.2%}")
    log_trade("sell", fill, qty, reason, s["cash"])


# ------------------------------------------------------------
# Main bot loop
# ------------------------------------------------------------
def run():
    if MODE == "live":
        print("\n!!! LIVE MODE: this will trade REAL money !!!")
        print(f"Budget cap: {BUDGET} USDT on {EXCHANGE_ID} {SYMBOL}")
        if input("Type YES to continue: ").strip() != "YES":
            return
    ex = make_exchange(with_keys=(MODE == "live"))
    s = load_state()
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    log.info(f"Bot started | mode={MODE} | {SYMBOL} {TIMEFRAME} | MA {FAST}/{SLOW}")

    try:
        while True:
            if os.path.exists(STOP_FILE):
                log.info("STOP file found. Shutting down (position left as is).")
                break

            price = ex.fetch_ticker(SYMBOL)["last"]
            equity = s["cash"] + s["qty"] * price

            # new UTC day -> reset the daily loss reference
            today = str(datetime.now(timezone.utc).date())
            if today != s["day"]:
                s["day"], s["day_start_equity"], s["halted"] = today, equity, False

            # daily loss circuit breaker
            if not s["halted"] and equity < s["day_start_equity"] * (1 - MAX_DAILY_LOSS_PCT):
                log.warning("Max daily loss hit. Closing position and halting until tomorrow.")
                sell(ex, s, price, "daily loss limit")
                s["halted"] = True

            # stop-loss (checked every poll)
            if s["qty"] > 0 and price <= s["entry"] * (1 - STOP_LOSS_PCT):
                sell(ex, s, price, "stop-loss")

            # strategy signal on the last CLOSED candle
            if not s["halted"]:
                df = add_indicators(to_df(ex.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=SLOW + 50)))
                df = df.iloc[:-1].reset_index(drop=True)   # drop the still-forming candle
                i = len(df) - 1
                candle_time = str(df["time"].iloc[i])
                if candle_time != s["last_signal_time"]:
                    s["last_signal_time"] = candle_time
                    if s["qty"] == 0 and cross_up(df, i):
                        buy(ex, s, price, "MA cross up")
                    elif s["qty"] > 0 and cross_down(df, i):
                        sell(ex, s, price, "MA cross down")

            equity = s["cash"] + s["qty"] * price
            log.info(f"price={price:.2f} | cash={s['cash']:.2f} | qty={s['qty']:.6f} | equity={equity:.2f}")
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
    if cmd == "backtest":
        backtest()
    elif cmd == "run":
        run()
    else:
        print("Usage: python bot.py backtest | python bot.py run")