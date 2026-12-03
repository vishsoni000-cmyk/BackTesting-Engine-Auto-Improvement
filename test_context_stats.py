import io
from datetime import datetime, timedelta, timezone
from math import sqrt
from unittest.mock import Mock

import pytest

from context_stats import (buy_hold, candidates, monte_carlo, read_window,
                           statistics_block, trade_groups)


def test_four_closed_trades():
    trades = [
        dict(direction=side, net=net, gross=net + 2, R=net / 2, exit=date + "T00:00:00Z")
        for side, net, date in [("Long", -1, "2025-01-29"), ("Short", -1, "2025-01-31"),
                                ("Long", 3, "2025-02-01"), ("Short", 3, "2025-02-04")]
    ]
    # Move the second loss to Long so accidentally pooling the sides fails.
    trades[1]["direction"] = "Long"
    sides, months = trade_groups(trades)
    assert sides["Long"] == pytest.approx((3, 100 / 3, 7, 1, 1 / 6))
    assert sides["Short"] == (1, 100, 5, 3, 1.5)
    assert months == {"2025-01": (2, -2), "2025-02": (2, 6)}
    rows, sd, needed = statistics_block(trades)
    # Each endpoint has mass (1/2)^4, so both lie inside the outer 6.25% tails.
    assert rows[0][1:] == pytest.approx((1, -1, 3, sqrt(3) / 2))
    assert rows[1][1:] == pytest.approx((3, 1, 5, 3 * sqrt(3) / 2))
    assert sd == pytest.approx(2 / sqrt(3))
    assert needed == 1046


def five_bars():
    path = Mock()
    data = "timestamp,open,close\n" + "".join(
        f"2025-01-01T0{i}:00:00Z,{o},{c}\n"
        for i, (o, c) in enumerate([(100, 110), (110, 120), (120, 90), (90, 105), (105, 110)])
    )
    path.open.side_effect = lambda **kwargs: io.StringIO(data)
    run = dict(first="2025-01-01T00:00:00Z", last="2025-01-01T04:00:00Z", bars=5, step=3600)
    return path, run


def test_buy_hold_five_bar_csv():
    path, run = five_bars()
    bars = read_window(path, run)
    # One coin: entry fill 101 plus 0.101 fee, exit fill 108.90 less 0.10890.
    assert buy_hold(bars, 101.101, .01, .001) == pytest.approx((7.6901, -30, -25))


@pytest.mark.parametrize("field", ["first", "last"])
def test_exact_window_required(field):
    path, run = five_bars()
    run[field] = "2024-12-31T23:00:00Z" if field == "first" else "2025-01-01T05:00:00Z"
    with pytest.raises(ValueError, match="first and last"):
        read_window(path, run)


def test_random_entry_reproducible():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    bars = [(start + timedelta(hours=i), 100 + i, (100 + i) * 1.05) for i in range(20)]
    pool = candidates(bars, .015, .03, .0005, .001)
    assert len(pool) == 38
    assert all(exit_bar == entry_bar + 1 for entry_bar, exit_bar, _ in pool)
    assert pool[1][2] == pytest.approx(
        ((101 * .9995 - 100 * 1.0005) - .001 * (101 * .9995 + 100 * 1.0005))
        / (100 * 1.0005 * 1.001))
    results = monte_carlo(pool, 4, 10000, runs=25, seed=7)
    assert len(set(results)) > 1
    assert results == monte_carlo(pool, 4, 10000, runs=25, seed=7)
    assert results != monte_carlo(pool, 4, 10000, runs=25, seed=8)
