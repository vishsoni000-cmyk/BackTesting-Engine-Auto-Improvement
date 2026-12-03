from dataclasses import replace

import pandas as pd
import pytest

from test_p2 import _bars, _costs, _spec
from engine import run_backtest
from indicators import vwap
from spec import Condition, UnsupportedError


_R_TRAILING = {"unit": "r_multiple", "activate_at_r": 1, "distance_r": 0.5}


def _run(side, *rows, trailing=None):
    op = "cross_above" if side == "long" else "cross_below"
    spec = _spec(
        conditions=[Condition({"ind": "ema", "n": 2}, op, {"ind": "vwap"})],
        stop={"unit": "indicator_pct", "ind": {"ind": "vwap"}, "value": 0.0033},
        target={"unit": "r_multiple", "value": 2},
    )
    spec = replace(spec, entry={**spec.entry, "side": side},
                   exit={**spec.exit, "trailing": trailing})
    closes = (100, 90, 110) if side == "long" else (100, 110, 90)
    bars = _bars([(price, price, price, price, 1) for price in closes] + list(rows))
    return run_backtest(spec, bars, _costs(), initial_capital=1000)


@pytest.mark.parametrize("side, entry_bar, reason, exit_price", [
    ("long", (104, 114, 99, 108, 10), "sl", 99.67),
    ("long", (104, 114, 101, 108, 10), "tp", 112.66),
    ("short", (96, 101, 86, 92, 10), "sl", 100.33),
    ("short", (96, 99, 86, 92, 10), "tp", 87.34),
])
def test_signal_bar_vwap_sets_stop_and_r_target(side, entry_bar, reason, exit_price):
    trades, curve = _run(side, entry_bar)
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["entry_time"] == curve.index[3]
    assert trade["entry"] == entry_bar[0]
    assert trade["risk_per_unit"] == pytest.approx(4.33)
    assert trade["exit_reason"] == reason
    assert trade["exit"] == pytest.approx(exit_price)
    ledger = curve.attrs["assumptions_ledger"].entries
    assert ledger["vwap.anchor"] == "utc_day"
    assert ledger["vwap.price"] == "typical"


def test_gap_through_anchored_stop_fills_at_open():
    trades, _ = _run("long", (104, 105, 103, 104, 0), (98, 114, 97, 104, 0))
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "sl"
    assert trades.iloc[0]["exit"] == 98


def test_vwap_resets_at_utc_midnight_and_is_causal():
    bars = _bars([
        (100, 106, 97, 100, 2),
        (105, 109, 103, 109, 1),
        (110, 110, 110, 110, 0),
        (120, 120, 120, 120, 5),
    ])
    bars.index = pd.date_range("2024-01-01 22:00", periods=4, freq="h", tz="UTC").tz_convert("Asia/Kolkata")
    full = vwap(bars)
    expected = pd.Series([101, 103, float("nan"), 120], index=bars.index, dtype=float)
    pd.testing.assert_series_equal(full, expected)
    for length in range(1, len(bars)):
        pd.testing.assert_series_equal(vwap(bars.iloc[:length]), full.iloc[:length])


@pytest.mark.parametrize("side, opening", [("long", 99), ("long", 99.67), ("short", 101)])
def test_nonpositive_risk_skips_entry(side, opening):
    trades, curve = _run(side, (opening, opening, opening, opening, 0))
    assert trades.empty
    assert curve.attrs["skipped_nonpositive_risk"] == 1
    assert not curve["exposed"].any()


@pytest.mark.parametrize("stop, target", [
    ({"unit": "unknown", "value": 1}, None),
    (None, {"unit": "r_multiple", "value": 2}),
])
def test_unsupported_exit_units_or_combinations(stop, target):
    with pytest.raises(UnsupportedError):
        _spec(stop=stop, target=target)


@pytest.mark.parametrize("side, rows, expected", [
    ("long", [(104, 109, 103, 108, 0), (108, 112, 107, 111, 0),
              (111, 111, 110, 110, 0), (110, 111, 109, 110, 0)], 109.835),
    ("short", [(96, 97, 91, 92, 0), (92, 93, 88, 89, 0),
               (89, 90, 89, 90, 0), (90, 91, 89, 90, 0)], 90.165),
])
def test_r_trail_uses_completed_bars_and_never_retreats(side, rows, expected):
    trades, curve = _run(side, *rows, trailing=_R_TRAILING)
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "trail"
    assert trade["exit"] == pytest.approx(expected)
    assert trade["exit_time"] == curve.index[6]
    assert trade["trail_activated"]
    assert trade["trail_activation_time"] == curve.index[3]
    ledger = curve.attrs["assumptions_ledger"].entries
    assert ledger["trail.reference"] == "completed_bar_extremes"
    assert ledger["trail.update"] == "next_bar"


@pytest.mark.parametrize("bar, reason, price", [
    ((105, 114, 97, 108, 0), "trail", 105),
    ((108, 114, 105, 108, 0), "trail", 106.835),
    ((108, 114, 97, 108, 0), "sl", 99.67),
    ((108, 110, 97, 108, 0), "trail", 106.835),
])
def test_r_trail_gap_and_intrabar_precedence(bar, reason, price):
    trades, _ = _run("long", (104, 109, 103, 108, 0), bar, trailing=_R_TRAILING)
    trade = trades.iloc[0]
    assert trade["exit_reason"] == reason
    assert trade["exit"] == pytest.approx(price)


def test_r_trail_leaves_original_stop_in_force_until_tighter():
    trades, _ = _run("long", (104, 109, 103, 108, 0), (108, 109, 98, 108, 0),
                     trailing={**_R_TRAILING, "distance_r": 3})
    trade = trades.iloc[0]
    assert trade["trail_activated"]
    assert trade["exit_reason"] == "sl"
    assert trade["exit"] == pytest.approx(99.67)


def test_open_trade_records_r_trail_activation():
    trades, curve = _run("long", (104, 109, 103, 108, 0), trailing=_R_TRAILING)
    trade = trades.iloc[0]
    assert trade["status"] == "open"
    assert trade["trail_activated"]
    assert trade["trail_activation_time"] == curve.index[3]


def test_stopped_trade_cannot_activate_r_trail_on_exit_bar():
    trades, _ = _run("long", (104, 109, 98, 108, 0), trailing=_R_TRAILING)
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "sl"
    assert not trade["trail_activated"]
    assert pd.isna(trade["trail_activation_time"])


@pytest.mark.parametrize("stop, trailing", [
    (None, _R_TRAILING),
    ({"unit": "price", "value": 1}, _R_TRAILING),
    (None, {"unit": "unknown"}),
])
def test_unsupported_trailing_units_or_combinations(stop, trailing):
    spec = _spec(stop=stop)
    with pytest.raises(UnsupportedError):
        replace(spec, exit={**spec.exit, "trailing": trailing}).validate()
