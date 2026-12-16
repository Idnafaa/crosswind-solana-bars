"""Crosswind: breadth-gated rotation for hourly Solana bars.

Seventy-two bars is short and the prize bar is an equal buy-and-hold
basket, so Crosswind spends most of its time mostly in cash. A tenth of
capital starts spread over the whole universe so a sudden lift is never
missed outright. From bar twelve, every twelve bars, it re-ranks the
universe by a blend of fast-versus-slow EMA gap and eighteen-bar return,
both divided by realised volatility, and holds the best three at
inverse-volatility weights. How much it holds at all depends on breadth:
only when most symbols are rising over twelve bars and the median move
is clearly positive does exposure jump near full; a middling tape gets
about a fifth, a weak tape even less. Positions are cut on a tight cost
stop or a give-back from their peak close.

Deterministic: only harness bars drive every decision.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars  # noqa: E402

STARTER = 0.10
FIRST_TURN = 12
TURN_EVERY = 12
KEEP = 3
CAP = 0.23
EMA_FAST = 3
EMA_SLOW = 9
RETURN_SPAN = 18
GAP_WEIGHT = 1.0
RETURN_WEIGHT = 0.6
BREADTH_STRONG = 0.70
MEDIAN_STRONG = 0.02
BREADTH_MID = 0.42
EXPOSURE_STRONG = 0.88
EXPOSURE_MID = 0.22
EXPOSURE_WEAK = 0.16
COST_STOP = 0.03
PEAK_GIVEBACK = 0.07
DUST = 0.025            # skip rebalances under 2.5% of equity
MIN_BUY_UNITS = 20_000_000
SLIPPAGE_BPS = 800


def _ema(values, span):
    step = 2.0 / (span + 1)
    level = values[0]
    for value in values[1:]:
        level = value * step + level * (1.0 - step)
    return level


class Crosswind:
    def __init__(self):
        self.history = {}
        self.peaks = {}
        self.launched = False
        self.deferred = None

    def _rank_score(self, symbol):
        series = self.history.get(symbol) or []
        if len(series) < 6:
            return None
        gap = _ema(series, EMA_FAST) / _ema(series, EMA_SLOW) - 1.0
        span = min(RETURN_SPAN, len(series) - 1)
        drift = series[-1] / series[-1 - span] - 1.0
        window = series[-(span + 1):]
        steps = [math.log(window[i + 1] / window[i]) for i in range(span)]
        noise = statistics.pstdev(steps) * math.sqrt(span) if span > 2 else 0.01
        noise = max(noise, 0.006)
        return (GAP_WEIGHT * gap + RETURN_WEIGHT * drift) / noise, noise

    def _exposure(self, symbols):
        moves = []
        for symbol in symbols:
            series = self.history.get(symbol) or []
            span = min(12, len(series) - 1)
            if span >= 4:
                moves.append(series[-1] / series[-1 - span] - 1.0)
        if not moves:
            return EXPOSURE_WEAK
        breadth = sum(1 for move in moves if move > 0) / len(moves)
        median = statistics.median(moves)
        if breadth >= BREADTH_STRONG and median > MEDIAN_STRONG:
            return EXPOSURE_STRONG
        if breadth >= BREADTH_MID:
            return EXPOSURE_MID
        return EXPOSURE_WEAK

    def _desired(self, symbols):
        scored = {}
        for symbol in symbols:
            result = self._rank_score(symbol)
            if result is not None:
                scored[symbol] = result
        order = sorted(scored, key=lambda s: (-scored[s][0], s))
        picked = [s for s in order if scored[s][0] > 0][:KEEP]
        desired = {s: 0.0 for s in symbols}
        if not picked:
            return desired
        exposure = self._exposure(symbols)
        raw = {s: math.sqrt(max(scored[s][0], 0.01)) / scored[s][1] for s in picked}
        total = sum(raw.values())
        for symbol in picked:
            desired[symbol] = min(CAP, exposure * raw[symbol] / total)
        return desired

    def _weight(self, state, symbol):
        holding = state.positions.get(symbol)
        if holding is None or state.equity <= 0:
            return 0.0
        return state.value(symbol, holding.qty) / state.equity

    def _opening_basket(self, state, symbols):
        priced = [s for s in symbols if state.close(s) is not None]
        if not priced:
            return []
        each = int(state.equity * STARTER) // len(priced)
        floor = int(state.hello["fees"]["min_notional_quote_units"])
        if each < floor:
            return []
        return [{"side": "buy", "symbol": s, "notional_quote_units": each,
                 "max_slippage_bps": SLIPPAGE_BPS} for s in priced]

    def _cuts(self, state):
        orders = []
        for symbol in sorted(state.positions):
            holding = state.positions[symbol]
            close = state.close(symbol)
            if close is not None:
                self.peaks[symbol] = max(self.peaks.get(symbol, close), close)
            worth = state.value(symbol, holding.qty)
            cost_hit = holding.cost > 0 and worth / holding.cost - 1.0 < -COST_STOP
            peak = self.peaks.get(symbol)
            peak_hit = bool(peak) and close is not None and close / peak - 1.0 < -PEAK_GIVEBACK
            if cost_hit or peak_hit:
                orders.append({"side": "sell", "symbol": symbol,
                               "qty": holding.qty, "max_slippage_bps": SLIPPAGE_BPS})
                self.peaks.pop(symbol, None)
        return orders

    def _buy_side(self, state, desired):
        orders = []
        budget = int(state.cash * 0.98)
        floor = int(state.hello["fees"]["min_notional_quote_units"])
        for symbol in sorted(desired, key=lambda s: (-desired[s], s)):
            goal = desired[symbol]
            if goal <= 0:
                continue
            shortfall = (goal - self._weight(state, symbol)) * state.equity
            if shortfall <= state.equity * DUST:
                continue
            amount = int(min(shortfall, budget, state.weight_room(symbol)))
            if amount < max(floor, MIN_BUY_UNITS):
                continue
            orders.append({"side": "buy", "symbol": symbol,
                           "notional_quote_units": amount,
                           "max_slippage_bps": SLIPPAGE_BPS})
            budget -= amount
            if budget <= 0:
                break
        return orders

    def _turn(self, state, symbols):
        desired = self._desired(symbols)
        sells = []
        for symbol in sorted(state.positions):
            goal = desired.get(symbol, 0.0)
            weight = self._weight(state, symbol)
            holding = state.positions[symbol]
            if goal <= 0:
                sells.append({"side": "sell", "symbol": symbol,
                              "qty": holding.qty, "max_slippage_bps": SLIPPAGE_BPS})
                self.peaks.pop(symbol, None)
            elif weight > goal * 1.4:
                trim = int(holding.qty * (1.0 - goal / weight))
                if trim > 0:
                    sells.append({"side": "sell", "symbol": symbol,
                                  "qty": trim, "max_slippage_bps": SLIPPAGE_BPS})
        buys = self._buy_side(state, desired)
        if sells and buys and sum(o["notional_quote_units"] for o in buys) > state.cash * 0.98:
            self.deferred = desired
            return sells
        return sells + buys

    def on_batch(self, state, batch):
        symbols = [entry["symbol"] for entry in state.hello["symbols"]]
        for symbol in symbols:
            close = state.close(symbol)
            if close is not None:
                self.history.setdefault(symbol, []).append(close)
                if symbol in state.positions:
                    self.peaks[symbol] = max(self.peaks.get(symbol, close), close)
        if state.warming_up:
            return []
        if not self.launched:
            self.launched = True
            return self._opening_basket(state, symbols)
        if self.deferred is not None:
            desired, self.deferred = self.deferred, None
            return self._buy_side(state, desired)
        cuts = self._cuts(state)
        if cuts:
            return cuts
        seq = batch["seq"] - state.warmup_bars
        if seq >= FIRST_TURN and (seq - FIRST_TURN) % TURN_EVERY == 0:
            return self._turn(state, symbols)
        return []


_bot = Crosswind()


def on_batch(state, batch):
    return _bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
