from dataclasses import replace

import pytest

from test_p2 import _bars, _costs, _spec
from engine import run_backtest
from spec import UnsupportedError


def _run(rows, *, side="long", stop=None, target=None, trailing=None, costs=None):
    spec = _spec(stop=stop, target=target)
    spec = replace(spec, entry={**spec.entry, "side": side}, exit={**spec.exit, "trailing": trailing})
    bars = _bars(rows)
    trades, curve = run_backtest(spec, bars, costs if costs is not None else _costs(), initial_capital=1000)
    assert len(trades) == 1
    return trades.iloc[0], curve


def test_short_pnl_matches_hand_calculation_with_costs():
    costs = _costs()
    costs.update(transaction_tax_buy_rate=0.01, transaction_tax_sell_rate=0.02)
    trade, curve = _run([
        (95, 95, 95, 95, 1),
        (100, 102, 89, 92, 0),
    ], side="short", stop={"unit": "price", "value": 8}, target={"unit": "pct", "value": 0.10}, costs=costs)

    assert trade["entry_time"] == curve.index[1]
    assert trade["side"] == "short"
    assert trade["exit_reason"] == "tp"
    assert trade["exit"] == 90
    assert trade["gross_pnl"] == 20
    assert trade["cost_items"]["transaction_tax"] == pytest.approx(5.8)
    assert trade["net_pnl"] == pytest.approx(14.2)
    assert curve["equity"].iloc[-1] == pytest.approx(1014.2)


def test_pct_stop_uses_entry_fill_price():
    trade, _ = _run([
        (80, 80, 80, 80, 1),
        (120, 121, 113, 115, 0),
    ], stop={"unit": "pct", "value": 0.05})

    assert trade["exit_reason"] == "sl"
    assert trade["exit"] == 114


@pytest.mark.parametrize("future_high", [101, 160])
def test_atr_stop_stays_fixed_at_signal_bar_value(future_high):
    trade, curve = _run([
        (100, 102, 98, 100, 0),
        (102, 108, 100, 102, 1),
        (100, future_high, 96, 98, 0),
        (100, 104, 90, 94, 0),
    ], stop={"unit": "atr", "value": 1, "atr_n": 2})

    assert trade["entry_time"] == curve.index[2]
    assert trade["exit_time"] == curve.index[3]
    assert trade["exit_reason"] == "sl"
    assert trade["exit"] == 94


def test_short_same_bar_stop_and_target_fill_at_stop():
    trade, _ = _run([
        (100, 100, 100, 100, 1),
        (100, 110, 90, 100, 0),
    ], side="short", stop=8, target=8)

    assert trade["exit_reason"] == "sl"
    assert trade["exit"] == 108
    assert trade["gross_pnl"] == -16


@pytest.mark.parametrize("side, entry_bar, next_bar, exit_price", [
    ("long", (100, 115, 96, 113, 0), (112, 113, 109, 110, 0), 110),
    ("short", (100, 104, 85, 87, 0), (88, 91, 87, 90, 0), 90),
])
def test_trailing_stop_updates_for_next_bar(side, entry_bar, next_bar, exit_price):
    trade, curve = _run([
        (100, 103, 98, 100, 1),
        entry_bar,
        next_bar,
    ], side=side, trailing={"unit": "atr", "value": 1, "atr_n": 1})

    assert trade["exit_time"] == curve.index[2]
    assert trade["exit_reason"] == "sl"
    assert trade["exit"] == exit_price


@pytest.mark.parametrize("field", ["sl", "tp", "trailing"])
def test_unknown_exit_unit_is_rejected(field):
    spec = _spec()
    invalid = replace(spec, exit={**spec.exit, field: {"unit": "ticks", "value": 1}})
    with pytest.raises(UnsupportedError):
        invalid.validate()
