"""
MultiBot.py - runs 5 stock paper-trading bots in one process and feeds dashboard.html.
"""

import functools
import json
import os
import threading
import time
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import LearningBot as B

# ---------------- settings ----------------
STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "SPY"]
DATA_DIR = os.environ.get("BOT_DATA_DIR", ".")
DASH_HOST = os.environ.get("DASH_HOST", "127.0.0.1")
DASH_PORT = int(os.environ.get("PORT", "8000"))
STATUS_FILE = os.path.join(DATA_DIR, "status.json")
# ------------------------------------------

os.makedirs(DATA_DIR, exist_ok=True)
B.JOURNAL_FILE = os.path.join(DATA_DIR, "journal.csv")
B.HISTORY_FILE = os.path.join(DATA_DIR, "journal_history.csv")
B.RULES_FILE = os.path.join(DATA_DIR, "learned_rules.json")
B.LOG_FILE = os.path.join(DATA_DIR, "bot.log")
B.STOP_FILE = os.path.join(DATA_DIR, "STOP")


def state_path(symbol):
    return os.path.join(DATA_DIR, f"state_{B.MODE}_{symbol}.json")


def write_status(states, prices):
    j = B.read_journal(B.JOURNAL_FILE)
    if len(j) and "symbol" in j.columns and "mode" in j.columns:
        j = j[j["mode"] == B.MODE]
    else:
        j = j.iloc[0:0]

    bots = []
    for sym in STOCKS:
        s, price = states[sym], prices.get(sym)
        mine = j[j["symbol"] == sym] if len(j) else j
        ref_price = price if price is not None else (s.get("entry") or 0.0)
        equity = s["cash"] + s["qty"] * ref_price
        win_rate = round(float((mine["pnl"].astype(float) > 0).mean()) * 100, 1) if len(mine) else None
        bots.append({
            "coin": sym, "symbol": sym, "price": price,
            "equity": round(equity, 2), "pnl_pct": round((equity / B.BUDGET - 1) * 100, 2),
            "in_position": s["qty"] > 0, "entry": s["entry"],
            "trades": int(len(mine)),
            "win_rate": win_rate,
            "halted": bool(s.get("halted")),
        })
    status = {
        "updated": datetime.now(timezone.utc).isoformat(),
        "mode": B.MODE,
        "timeframe": B.TIMEFRAME,
        "strategy": __import__("Strategies").describe(B.STRATEGY) if B.STRATEGY else None,
        "budget_per_bot": B.BUDGET,
        "bots": bots,
        "total_equity": round(sum(b["equity"] for b in bots), 2),
        "total_budget": B.BUDGET * len(bots),
        "total_trades": int(len(j)),
        "needed_trades": B.MIN_PAPER_TRADES,
        "lessons": len(B.RULES.get("avoid", [])),
    }
    save_status(status)


def save_status(status):
    tmp = STATUS_FILE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f)
        for _ in range(8):
            try:
                os.replace(tmp, STATUS_FILE)
                return
            except PermissionError:
                time.sleep(0.25)
        with open(STATUS_FILE, "w", encoding="utf-8") as f:
            json.dump(status, f)
    except Exception as e:
        B.log.warning(f"Could not update {STATUS_FILE}: {e}")


class DashboardHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        clean = self.path.split("?")[0]
        if clean in ("/", "/dashboard.html"):
            self._send_file("dashboard.html", "text/html; charset=utf-8")
        elif clean == "/status.json":
            if os.path.exists(STATUS_FILE):
                self._send_file(STATUS_FILE, "application/json")
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def _send_file(self, filepath, content_type):
        try:
            with open(filepath, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            self.send_error(404)

    def log_message(self, *args):
        pass


def start_dashboard():
    try:
        server = ThreadingHTTPServer((DASH_HOST, DASH_PORT), DashboardHandler)
    except OSError as e:
        B.log.warning(f"Dashboard could not start on port {DASH_PORT}: {e}")
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    B.log.info(f"Dashboard listening on http://{DASH_HOST}:{DASH_PORT}")


def main():
    B.MODE = "paper"
    B.load_strategy()
    ex = B.make_exchange()
    B.TF_SECONDS = ex.parse_timeframe(B.TIMEFRAME)
    B.RULES = B.load_rules()
    if os.path.exists(B.STOP_FILE):
        os.remove(B.STOP_FILE)

    states = {sym: B.load_state(state_path(sym)) for sym in STOCKS}
    prices = {}
    B.log.info(f"MultiBot (Stocks) started | mode=PAPER | {len(STOCKS)} tickers | {B.TIMEFRAME} | data={DATA_DIR}")
    start_dashboard()

    try:
        while True:
            if os.path.exists(B.STOP_FILE):
                B.log.info("STOP file found. Shutting down.")
                break
            for sym in STOCKS:
                B.SYMBOL = sym
                try:
                    prices[sym], _ = B.step(ex, states[sym])
                    B.save_state(states[sym], state_path(sym))
                except Exception as e:
                    B.log.error(f"{sym}: {e}")
            try:
                write_status(states, prices)
            except Exception as e:
                B.log.warning(f"Dashboard update failed: {e}")
            time.sleep(B.POLL_SECONDS)
    except KeyboardInterrupt:
        B.log.info("Stopped by user (Ctrl+C).")
    finally:
        for sym in STOCKS:
            B.save_state(states[sym], state_path(sym))


if __name__ == "__main__":
    main()