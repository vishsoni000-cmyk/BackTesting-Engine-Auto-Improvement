"""Resting orders evaluated in chronological source-bar order."""
from dataclasses import dataclass
from math import isfinite


@dataclass
class Order:
    kind: str
    side: int
    stop: float | None = None
    limit: float | None = None
    triggered: bool = False
    filled: bool = False

    def __post_init__(self):
        if self.kind not in {"market", "limit", "stop", "stop-limit"} or self.side not in (-1, 1):
            raise ValueError("Unknown order kind or side")
        for value, required in ((self.stop, self.kind in {"stop", "stop-limit"}),
                                (self.limit, self.kind in {"limit", "stop-limit"})):
            if required != (value is not None) or (value is not None and (not isfinite(value) or value <= 0)):
                raise ValueError("Invalid order price")

    def match(self, opening, high, low, close):
        """Return a raw fill price once. side=1 buys, side=-1 sells."""
        if self.filled:
            return None
        direction = self.side
        adverse = high if direction == 1 else low
        favorable = low if direction == 1 else high
        if self.kind == "market":
            price = opening
        elif self.stop is not None and not self.triggered:
            if direction * (adverse - self.stop) < 0:
                return None
            self.triggered = True
            at_open = direction * (opening - self.stop) >= 0
            activation = opening if at_open else self.stop
            if self.kind == "stop":
                price = activation
            elif direction * (activation - self.limit) < 0:
                price = activation
            elif direction * ((favorable if at_open else close) - self.limit) < 0:
                price = self.limit
            else:
                return None
        elif direction * (favorable - self.limit) < 0:
            price = min(opening, self.limit) if direction == 1 else max(opening, self.limit)
        else:
            return None
        self.filled = True
        return price


def bracket_fill(side, stop, target, opening, high, low, close):
    """Resolve resting exit legs for a position. Caller cancels sibling on fill."""
    limit = Order("limit", -side, limit=target)
    if side * (opening - target) > 0:
        return "target", opening
    price = Order("stop", -side, stop=stop).match(opening, high, low, close)
    if price is not None:
        return "stop", price
    price = limit.match(opening, high, low, close)
    return ("target", price) if price is not None else None

def replay_order(order, minute_bars, active_from):
    """Replay an order submitted at a completed signal's close on UTC minute bars."""
    from ..rule_strategy import timeframe_bars, interval
    import pandas as pd

    bars = timeframe_bars(minute_bars, None)
    if interval(bars) != pd.Timedelta(minutes=1) or not bars.timestamp.dt.floor("min").equals(bars.timestamp):
        raise ValueError("Provide uninterrupted aligned one-minute execution bars")
    start = pd.Timestamp(active_from)
    if start.tzinfo is None or start != start.floor("min"):
        raise ValueError("Order activation requires a timezone-aware minute boundary")
    for bar in bars[bars.timestamp >= start].itertuples():
        price = order.match(bar.open, bar.high, bar.low, bar.close)
        if price is not None:
            return bar.timestamp, price
    return None

from .costs import ExecutionConfig, FILL_COLUMNS
