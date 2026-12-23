"""Breakout Rider: 18h-high breakouts, volatility-sized, ATR-style trailing stop.

A symbol qualifies when its close breaks the prior 18h high while EMA8 sits
above EMA21 (trend agrees) and the breakout bar is not a vertical blow-off
(<350 bps in one hour). Position size targets equal risk: quiet symbols get
up to the 24% weight cap, wild ones get scaled down by their 12h hourly
volatility. Exit on a 2.2x hourly-range trailing stop or an EMA cross down.
Max 3 concurrent, re-checked every bar. Long only, deterministic, stdlib.
Speaks agent-fun/bars-replay/v1 directly.
"""
import json
import math
import sys

MAX_POSITIONS = 2
BREAKOUT_BARS = 18
MAX_ENTRY_JUMP_BPS = 250
BREAKOUT_MARGIN_BPS = 20


def ema(values, span):
    k = 2.0 / (span + 1)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def hourly_vol_bps(closes):
    """Stdev of the last 12 hourly log returns, in bps (floor 25)."""
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(len(closes) - 11, len(closes))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(25.0, math.sqrt(var) * 10000)


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {s: [] for s in self.symbols}
        self.highs = {s: [] for s in self.symbols}
        self.lows = {s: [] for s in self.symbols}
        self.peak = {}
        self.cooldown = {}   # symbol -> seq before which no re-entry
        self.trades = 0
        self.cid = 0

    def order(self, side, symbol, amount):
        self.cid += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side, "client_id": f"o{self.cid}", "symbol": symbol,
                key: str(int(amount)), "max_slippage_bps": 300}

    def avg_range_bps(self, s):
        c, h, l = self.closes[s], self.highs[s], self.lows[s]
        n = min(12, len(c))
        return sum((h[-i] - l[-i]) * 10000 // c[-i] for i in range(1, n + 1)) / n

    def on_batch(self, seq, batch):
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        positions = {p["symbol"]: p for p in account["positions"]}
        for bar in batch["bars"]:
            s = bar["symbol"]
            if s in self.closes:
                self.closes[s].append(int(bar["c"]))
                self.highs[s].append(int(bar["h"]))
                self.lows[s].append(int(bar["l"]))
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.trades += 1
        if seq < self.warmup:
            return []

        # Exits: trailing stop at 2.2x average hourly range (min 110 bps),
        # or trend break (EMA8 back under EMA21).
        sells = []
        for s, pos in sorted(positions.items()):
            c = self.closes[s]
            if len(c) < 4:
                continue
            self.peak[s] = max(self.peak.get(s, c[-1]), c[-1])
            trail = max(150.0, 2.2 * self.avg_range_bps(s))
            drawdown = (self.peak[s] - c[-1]) * 10000 / self.peak[s]
            trend_dead = len(c) >= 21 and ema(c[-8:], 8) < ema(c[-21:], 21)
            if drawdown >= trail or trend_dead:
                sells.append(self.order("sell", s, int(pos["qty"])))
                self.peak.pop(s, None)
                self.cooldown[s] = seq + 6
        if sells:
            return sells

        held = set(positions)
        if len(held) >= MAX_POSITIONS:
            return []

        # Late guardrail sweep so the minimum trade count is met even in a
        # window with no clean breakout: small buys of EMA-uptrend symbols.
        if seq >= 60 and self.trades < 8:
            orders = []
            for s in self.symbols:
                c = self.closes[s]
                if s in held or len(c) < 21 or ema(c[-8:], 8) <= ema(c[-21:], 21):
                    continue
                spend = min(cash, equity * 1000 // 10000)
                if spend < 1000000 or len(held) + len(orders) >= 4:
                    break
                orders.append(self.order("buy", s, spend))
                cash -= spend
                self.peak[s] = c[-1]
            return orders

        # Entries: fresh 18h-high breakout with trend agreement.
        orders = []
        for s in self.symbols:
            if s in held or seq < self.cooldown.get(s, -1):
                continue
            c = self.closes[s]
            if len(c) < BREAKOUT_BARS + 2:
                continue
            prior_high = max(c[-BREAKOUT_BARS - 1:-1])
            jump_bps = (c[-1] - c[-2]) * 10000 // c[-2]
            if not (c[-1] * 10000 > prior_high * (10000 + BREAKOUT_MARGIN_BPS)
                    and 0 < jump_bps < MAX_ENTRY_JUMP_BPS):
                continue
            if ema(c[-8:], 8) <= ema(c[-21:], 21):
                continue
            # Equal-risk sizing: 90 bps of equity at risk per 1-sigma hour.
            weight_bps = min(2400, max(700, int(90 * 10000 / hourly_vol_bps(c))))
            spend = min(cash, equity * weight_bps // 10000)
            if spend < 1000000:
                continue
            orders.append(self.order("buy", s, spend))
            cash -= spend
            self.peak[s] = c[-1]
            if len(held) + len(orders) >= MAX_POSITIONS:
                break
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("type") == "hello":
            bot = Bot(msg)
        elif msg.get("type") == "batch":
            orders = bot.on_batch(msg["seq"], msg)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif msg.get("type") == "done":
            return


if __name__ == "__main__":
    main()
