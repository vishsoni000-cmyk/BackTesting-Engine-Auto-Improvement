from collections.abc import Mapping
from dataclasses import dataclass
from datetime import time
from math import isfinite

import numpy as np
import pandas as pd

if __package__:
    from .costs import net_cost
    from .indicators import atr, evaluate_signals, indicator_values
    from .spec import StrategySpec, UnsupportedError
else:
    from costs import net_cost
    from indicators import atr, evaluate_signals, indicator_values
    from spec import StrategySpec, UnsupportedError


_TRADE_COLUMNS = [
    "entry_time", "exit_time", "side", "qty", "entry", "exit", "exit_reason",
    "gross_pnl", "cost_items", "funding_cost", "net_pnl", "r_multiple", "status",
    "unrealised_pnl", "risk_per_unit", "trail_activated", "trail_activation_time",
]

_NO_FUNDING = "funding NOT modelled; results exclude funding"


@dataclass
class _Position:
    entry_time: pd.Timestamp
    entry_bar: int
    entry: float
    qty: float
    best_price: float
    stop_price: float | None
    take_price: float | None
    trailing_distance: float | None
    initial_risk: float | None
    entry_cost: float
    funding_cost: float = 0.0
    trail_activation_time: pd.Timestamp | None = None

    @property
    def reserved(self):
        return self.qty * self.entry + self.entry_cost


def _session_mask(index, bounds):
    if bounds is None:
        return np.ones(len(index), dtype=bool)
    start, end = (time.fromisoformat(bounds[key]) for key in ("start", "end"))
    if start.tzinfo != end.tzinfo or (start.tzinfo is not None and index.tz is None):
        raise UnsupportedError("Session offsets must match and require timezone-aware bars")
    if start.tzinfo is not None:
        index = index.tz_convert(start.tzinfo)
        start, end = start.replace(tzinfo=None), end.replace(tzinfo=None)
    times = index.time
    if start <= end:
        return (times >= start) & (times <= end)
    return (times >= start) | (times <= end)


def _stop_price(position, direction):
    stops = []
    if position.stop_price is not None:
        stops.append(position.stop_price)
    if position.trailing_distance is not None:
        stops.append(position.best_price - direction * position.trailing_distance)
    return (max if direction == 1 else min)(stops, default=None)


def _stop_fill(position, direction, r_trailing):
    if r_trailing:
        if position.trail_activation_time is not None:
            trail_stop = position.best_price - direction * position.trailing_distance
            if direction * trail_stop > direction * position.stop_price:
                return trail_stop, "trail"
        return position.stop_price, "sl"
    return _stop_price(position, direction), "sl"


def _exit_distance(distance, opening, signal_bar, atr_by_period):
    if not isinstance(distance, Mapping):
        return distance
    value = distance["value"]
    if distance["unit"] == "pct":
        return value * opening
    if distance["unit"] == "atr":
        return value * atr_by_period[distance["atr_n"]][signal_bar]
    return value


def run_backtest(
    spec: StrategySpec,
    df: pd.DataFrame,
    cost_config: Mapping,
    *,
    initial_capital: float,
    entry_mask: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ledger = spec.validate()
    if isinstance(initial_capital, bool) or not isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be positive and finite")
    side = spec.entry.get("side", "long")
    direction = 1 if side == "long" else -1
    stop, target, trailing, time_stop = (spec.exit[key] for key in ("sl", "tp", "trailing", "time_stop"))
    anchored_stop = isinstance(stop, Mapping) and stop["unit"] == "indicator_pct"
    r_target = isinstance(target, Mapping) and target["unit"] == "r_multiple"
    r_trailing = isinstance(trailing, Mapping) and trailing["unit"] == "r_multiple"
    if "risk_pct" in spec.sizing and stop is None and trailing is None:
        raise UnsupportedError("risk_pct requires sl or trailing")
    ledger.entries.update({
        "exit.end_of_data": "mark_open_positions",
        "exit.trailing_reference": "completed_bar_highs" if side == "long" else "completed_bar_lows",
        "session_filter.inclusive": True,
        "sizing.quantity_unit": "fractional",
        "sizing.risk_pct_unit": "fraction",
        "sizing.leverage": "Leverage and liquidation are not modelled. New positions are limited to available capital at entry.",
    })
    funding_modelled = spec.market == "perp" and "funding_rates" in cost_config
    funding_unmodelled = spec.market == "perp" and not funding_modelled
    funding = iter(())
    if funding_modelled:
        funding = iter((pd.Timestamp(stamp), rate) for stamp, rate in cost_config["funding_rates"])
        ledger.entries["funding.notional_price"] = "Latest bar open at or before the funding timestamp"
        ledger.entries["funding.fill_order"] = "Opening fills precede funding at the same timestamp. Intrabar fills follow funding at the bar open."
    elif funding_unmodelled:
        ledger.entries["funding"] = _NO_FUNDING
    if "timestamp_assumption" in df.attrs:
        ledger.entries["timestamps"] = df.attrs["timestamp_assumption"]
    distances = (stop, target, trailing)
    if not any(isinstance(distance, Mapping) for distance in distances):
        ledger.entries["exit.distance_unit"] = "price"
    else:
        for name, distance in zip(("sl", "tp", "trailing"), distances):
            if distance is not None and not isinstance(distance, Mapping):
                ledger.entries[f"exit.{name}.unit"] = "price"
    for i, condition in enumerate(spec.entry["conditions"]):
        operands = condition if isinstance(condition, Mapping) else vars(condition)
        for name in ("left", "right"):
            value = operands[name]
            if isinstance(value, Mapping) and "ind" in value and value["ind"] not in ("atr", "vwap") and "col" not in value:
                ledger.entries[f"entry.conditions[{i}].{name}.col"] = "close"
    if anchored_stop and stop["ind"]["ind"] not in ("atr", "vwap") and "col" not in stop["ind"]:
        ledger.entries["exit.sl.ind.col"] = "close"

    bars = df.copy()
    if not isinstance(bars.index, pd.DatetimeIndex):
        bars.index = pd.DatetimeIndex(bars["timestamp"])
    index = bars.index
    if index.hasnans or not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Bars must have unique, increasing timestamps")
    local_days = index.tz_localize(None).normalize()
    in_range = (
        (local_days >= pd.Timestamp(spec.data_range["start"]))
        & (local_days <= pd.Timestamp(spec.data_range["end"]))
    )
    ohlc = ["open", "high", "low", "close"]
    prices = bars[ohlc].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("OHLC prices must be positive and finite")
    bars[ohlc] = prices
    signals = evaluate_signals(spec, bars).to_numpy()
    atr_periods = {
        distance["atr_n"] for distance in distances
        if isinstance(distance, Mapping) and distance["unit"] == "atr"
    }
    atr_by_period = {n: atr(bars, n).to_numpy() for n in atr_periods}
    if anchored_stop:
        anchored_prices = indicator_values(bars, stop["ind"]).to_numpy() * (1 - direction * stop["value"])
        signals = signals & np.isfinite(anchored_prices)
    eligible = _session_mask(index, spec.session_filter) & in_range
    entry_eligible = eligible
    if entry_mask is not None:
        if not entry_mask.index.equals(index) or entry_mask.dtype != bool:
            raise ValueError("Entry mask must contain one boolean for each bar")
        entry_eligible = eligible & entry_mask.to_numpy()

    cost_trade = {"side": side, "execution": spec.execution}
    ticks = cost_config["slippage_mode"] == "ticks"
    if ticks:
        cost_trade["tick_size"] = cost_config["tick_size"]

    def fill_costs(qty, entry, exit_price):
        return net_cost(
            dict(cost_trade, qty=qty, entry_price=entry, exit_price=exit_price), cost_config
        )

    cash = float(initial_capital)
    positions = []
    trades = []
    curve = []
    skipped_nonpositive_risk = 0
    signal_bar = None
    next_funding = next(funding, None)
    previous_open = None

    def settle_funding(price, rate):
        nonlocal cash
        for position in positions:
            charge = direction * position.qty * price * rate
            position.funding_cost += charge
            cash -= charge

    def close(position, stamp, price, reason):
        nonlocal cash
        costs = fill_costs(position.qty, position.entry, price)
        gross = direction * position.qty * (price - position.entry)
        net = gross - costs["total"] - position.funding_cost
        risk = position.qty * position.initial_risk if position.initial_risk is not None else None
        trades.append((
            position.entry_time, stamp, side, position.qty, position.entry, price, reason,
            gross, costs, np.nan if funding_unmodelled else position.funding_cost, net,
            net / risk if risk else np.nan,
            "closed", np.nan, position.initial_risk,
            position.trail_activation_time is not None, position.trail_activation_time or pd.NaT,
        ))
        cash += gross - costs["total"]

    for bar, (stamp, (opening, high, low, closing)) in enumerate(zip(index, prices)):
        if not in_range[bar]:
            continue
        funding_stamp = stamp.tz_localize("UTC") if next_funding is not None and index.tz is None else stamp
        while next_funding is not None and next_funding[0] < funding_stamp:
            settle_funding(previous_open, next_funding[1])
            next_funding = next(funding, None)
        previous_open = opening
        exposed = bool(positions)
        active = []
        for position in positions:
            stop_price, stop_reason = _stop_fill(position, direction, r_trailing)
            take_price = position.take_price
            if time_stop is not None and bar - position.entry_bar >= time_stop:
                close(position, stamp, opening, "time_stop")
            elif stop_price is not None and direction * opening <= direction * stop_price:
                close(position, stamp, opening, stop_reason)
            elif stop_price is None and take_price is not None and direction * opening >= direction * take_price:
                close(position, stamp, opening, "tp")
            else:
                active.append(position)
        positions = active

        if signal_bar is not None and entry_eligible[bar] and len(positions) < spec.max_positions:
            if anchored_stop:
                stop_price = anchored_prices[signal_bar]
                stop_distance = direction * (opening - stop_price)
            else:
                stop_distance = _exit_distance(stop, opening, signal_bar, atr_by_period)
                stop_price = opening - direction * stop_distance if stop_distance is not None else None
            trailing_distance = (trailing["distance_r"] * stop_distance if r_trailing
                                 else _exit_distance(trailing, opening, signal_bar, atr_by_period))
            if anchored_stop or r_target:
                initial_risk = stop_distance
            else:
                initial_risk = min(
                    (value for value in (stop_distance, trailing_distance) if value is not None),
                    default=None,
                )
            target_distance = (target["value"] * initial_risk if r_target
                               else _exit_distance(target, opening, signal_bar, atr_by_period))
            take_price = opening + direction * target_distance if target_distance is not None else None
            entry_costs = fill_costs(1, opening, 0)
            # A zero exit notional removes all exit fees except per-fill tick slippage.
            entry_fee = entry_costs["total"] - (entry_costs["slippage"] / 2 if ticks else 0)
            available = cash - sum(position.reserved for position in positions)
            equity_at_open = cash + sum(
                direction * position.qty * (opening - position.entry) - position.entry_cost
                for position in positions
            )
            available = min(available, equity_at_open - sum(position.qty * opening for position in positions))
            if (anchored_stop or r_target) and initial_risk <= 0:
                skipped_nonpositive_risk += 1
                desired = 0
            elif "fixed_qty" in spec.sizing:
                desired = spec.sizing["fixed_qty"]
            elif initial_risk:
                desired = equity_at_open * spec.sizing["risk_pct"] / initial_risk
            else:
                desired = 0
            qty = min(desired, available / (opening + entry_fee))
            if qty > 0:
                positions.append(_Position(
                    stamp, bar, opening, qty, opening, stop_price, take_price,
                    trailing_distance, initial_risk, qty * entry_fee,
                ))
                exposed = True

        if next_funding is not None and next_funding[0] == funding_stamp:
            settle_funding(opening, next_funding[1])
            next_funding = next(funding, None)

        active = []
        favorable, adverse = (high, low) if side == "long" else (low, high)
        for position in positions:
            stop_price, stop_reason = _stop_fill(position, direction, r_trailing)
            take_price = position.take_price
            hit_target = take_price is not None and direction * favorable >= direction * take_price
            if stop_price is not None and direction * adverse <= direction * stop_price:
                if stop_reason == "trail" and hit_target and direction * adverse <= direction * position.stop_price:
                    stop_price, stop_reason = position.stop_price, "sl"
                close(position, stamp, stop_price, stop_reason)
            elif hit_target:
                fill = max(opening, take_price) if side == "long" else min(opening, take_price)
                close(position, stamp, fill, "tp")
            else:
                if direction * favorable > direction * position.best_price:
                    position.best_price = favorable
                if r_trailing and position.trail_activation_time is None:
                    activation_price = position.entry + direction * trailing["activate_at_r"] * position.initial_risk
                    if direction * favorable >= direction * activation_price:
                        position.trail_activation_time = stamp
                active.append(position)
        positions = active
        equity = cash + sum(
            direction * position.qty * (closing - position.entry) - position.entry_cost
            for position in positions
        )
        curve.append((equity, exposed))
        signal_bar = None
        if signals[bar] and eligible[bar] and all(isfinite(values[bar]) for values in atr_by_period.values()):
            signal_bar = bar

    if positions:
        final_close = prices[in_range, 3][-1]
        for position in positions:
            unrealised_pnl = (
                direction * position.qty * (final_close - position.entry)
                - position.entry_cost - position.funding_cost
            )
            trades.append((
                position.entry_time, pd.NaT, side, position.qty, position.entry, np.nan, None,
                np.nan, None, np.nan if funding_unmodelled else position.funding_cost,
                np.nan, np.nan, "open", unrealised_pnl, position.initial_risk,
                position.trail_activation_time is not None, position.trail_activation_time or pd.NaT,
            ))

    equity_curve = pd.DataFrame(
        curve, columns=["equity", "exposed"], index=index[in_range]
    ).astype({"equity": float, "exposed": bool})
    equity_curve.attrs.update(initial_capital=float(initial_capital), assumptions_ledger=ledger,
                              skipped_nonpositive_risk=skipped_nonpositive_risk)
    if spec.market == "perp":
        equity_curve.attrs["funding_modelled"] = funding_modelled
    if "periods_per_year" in cost_config:
        equity_curve.attrs["periods_per_year"] = cost_config["periods_per_year"]
    return pd.DataFrame(trades, columns=_TRADE_COLUMNS).astype({"trail_activated": bool}), equity_curve
