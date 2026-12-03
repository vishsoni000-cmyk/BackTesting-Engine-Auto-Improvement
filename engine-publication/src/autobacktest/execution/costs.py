"""Execution costs in base quantity and quote currency."""
from dataclasses import asdict, dataclass
from math import inf, isfinite, sqrt

import pandas as pd


@dataclass(frozen=True)
class ExecutionConfig:
    participation: float | None = 0.10
    maker_fee_bps: float = 10
    taker_fee_bps: float = 10
    model: str = "impact"
    fixed_bps: float = 5
    spread_bps: float = 2
    range_fraction: float = 0.05
    impact_bps: float = 10
    adv_days: int = 20

    def __post_init__(self):
        if self.participation is not None and not 0.05 <= self.participation <= 0.10:
            raise ValueError("participation must be between 5% and 10%")
        if self.model not in ("fixed", "impact"):
            raise ValueError("Unknown slippage model")
        for rate in (self.maker_fee_bps, self.taker_fee_bps, self.fixed_bps,
                     self.spread_bps, self.impact_bps):
            if not 0 <= rate < 10000:
                raise ValueError("Cost in basis points must be in [0, 10000)")
        if not 0 <= self.range_fraction <= 1 or type(self.adv_days) is not int or self.adv_days < 1:
            raise ValueError("Invalid range fraction or ADV lookback")

    @classmethod
    def legacy(cls, fee_rate, slippage_rate):
        return cls(None, fee_rate*10000, fee_rate*10000, "fixed", slippage_rate*10000)

    def provenance(self):
        return dict(**asdict(self), adv_basis="mean complete preceding UTC days in base units",
                    range_basis="preceding source bar high-low divided by close",
                    capacity_basis="observed source bar base volume")

    def history(self, bars):
        if self.model == "fixed":
            return [(0., 0.)] * len(bars)
        days = bars.timestamp.dt.floor("D")
        daily = bars.volume.groupby(days).sum()
        steps = bars.timestamp.diff().dropna()
        if steps.nunique() > 1:
            raise ValueError("Impact costs require regularly spaced execution bars")
        if steps.empty:
            return [(float('nan'), float('nan'))] * len(bars)
        step = steps.iloc[0]
        complete = bars.volume.groupby(days).count() * step == pd.Timedelta(days=1)
        complete &= bars.timestamp.groupby(days).first().eq(daily.index)
        daily = daily.asfreq("D").where(complete)
        adv = days.map(daily.rolling(self.adv_days, min_periods=1).mean().shift())
        ranges = ((bars.high-bars.low)/bars.close).shift()
        return list(zip(ranges, adv))

    def capacity(self, volume):
        return inf if self.participation is None else self.participation * volume

    def fee_rate(self, liquidity):
        return (self.maker_fee_bps if liquidity == "maker" else self.taker_fee_bps)/10000

    def price(self, ref, side, qty, liquidity, history):
        if liquidity == "maker":
            return ref
        slip = self.fixed_bps/10000
        if self.model == "impact":
            prior_range, adv = history
            if not isfinite(prior_range) or (self.impact_bps and not (adv > 0)):
                return None
            impact = self.impact_bps * sqrt(qty/adv) if self.impact_bps else 0.
            slip = (self.spread_bps/2 + impact)/10000 + self.range_fraction*prior_range
        if side < 0 and slip >= 1:
            raise ValueError("Modeled slippage exhausts the sell price")
        return ref * (1 + side*slip)

    def buy_quantity(self, cash, ref, capacity, history):
        budget = cash/(1+self.fee_rate("taker"))
        high = min(capacity, budget/ref)
        price = self.price(ref, 1, high, "taker", history)
        if price is None:
            return 0.
        if self.model == "fixed" or not self.impact_bps or high*price <= budget:
            return min(high, budget/price)
        low = 0.
        for _ in range(55):
            mid = (low+high)/2
            if mid*self.price(ref, 1, mid, "taker", history) <= budget:
                low = mid
            else:
                high = mid
        return low

    def fill(self, timestamp, ref, side, qty, liquidity, history):
        price = self.price(ref, side, qty, liquidity, history)
        if price is None:
            return None
        notional = price*qty
        return dict(timestamp=timestamp, side="buy" if side > 0 else "sell",
                    price=price, quantity=qty, notional=notional,
                    fee=notional*self.fee_rate(liquidity), liquidity=liquidity,
                    reference_price=ref, slippage=side*(price-ref)*qty)


FILL_COLUMNS = ["timestamp", "side", "price", "quantity", "notional", "fee",
                "liquidity", "reference_price", "slippage"]
