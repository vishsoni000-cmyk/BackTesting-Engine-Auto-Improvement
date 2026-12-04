import numpy as np
import pandas as pd
import pytest

from autobacktest.structure_brief import StructureSetup, replay, swings

SETUP = StructureSetup(minutes=1440, ny_only=False)


@pytest.fixture(params=[1, -1], ids=["bullish", "bearish"])
def scenario(make_bars, request):
    # Six months of flat daily bars satisfy the real replay sample gate.
    # Descending highs (110, 106), descending lows (98, 95), then a break of 106.
    path = [100, 103, 110, 103, 98, 102, 106, 101, 95, 98, 101, 108, 110, 104, 105, 123]
    prices = np.r_[np.full(190, 100.0), path]
    bars = make_bars(len(prices), freq="D")
    prices = 100 + request.param * (prices - 100)
    bars["open"] = bars["close"] = prices
    bars["low"] = prices - 1
    bars["high"] = prices + 1
    # Candle two overlaps candle zero, so only candle three can confirm the gap.
    bars.loc[201, "low" if request.param == 1 else "high"] = 100
    return bars, request.param


def test_swing_first_visible_on_second_right_close(scenario):
    bars, side = scenario
    series = bars.high if side == 1 else bars.low
    confirmations = [
        bars.timestamp.iloc[i] + pd.Timedelta(days=1)
        for i in range(195)
        if swings(series.iloc[: i + 1].to_numpy(), i, side == 1)
    ]
    assert confirmations == [bars.timestamp.iloc[192] + pd.Timedelta(days=3)]


def test_fvg_first_visible_at_third_close_and_fills_afterward(scenario):
    bars, side = scenario
    for count, gaps in [(201, 0), (202, 0), (203, 1)]:
        result = replay(bars.iloc[:count], SETUP)
        counts = result.journal["metrics"]["Setup counts"]
        assert counts["confluent_gaps"] == counts["orders"] == gaps
        assert result.trades.empty
    first = replay(bars, SETUP).trades.iloc[0]
    assert first.timestamp == bars.timestamp.iloc[203]
    assert first.side == ("buy" if side == 1 else "sell")


def test_structural_truncation_preserves_trades(scenario):
    bars, _ = scenario
    cut = 205  # The retest filled and the position remains open at this boundary.
    full = replay(bars, SETUP).trades
    expected = full.loc[full.timestamp < bars.timestamp.iloc[cut]]
    assert len(expected) >= 1
    truncated = replay(bars.iloc[:cut], SETUP).trades
    actual = truncated.loc[truncated.timestamp < bars.timestamp.iloc[cut]]
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_random_future_preserves_structural_decisions(scenario, change_future):
    bars, _ = scenario
    cut = 204
    full = replay(bars, SETUP)
    changed = replay(change_future(bars, cut, 903), SETUP)
    boundary = bars.timestamp.iloc[cut]
    fills = full.trades.loc[full.trades.timestamp < boundary]
    assert len(fills) == 1
    pd.testing.assert_frame_equal(
        changed.trades.loc[changed.trades.timestamp < boundary], fills, check_exact=True
    )
    pd.testing.assert_frame_equal(
        changed.equity_curve.iloc[:cut], full.equity_curve.iloc[:cut], check_exact=True
    )


def test_capped_resting_entry_and_triggered_stop(scenario):
    from autobacktest.execution import ExecutionConfig
    bars, side = scenario
    # Two one-unit resting fills, then a stop gap. Its second unit exits next open.
    prices = [104, 104, 80, 110] if side == 1 else [96, 96, 120, 90]
    bars = pd.concat([bars, bars.tail(1)], ignore_index=True)
    bars.loc[206, "timestamp"] += pd.Timedelta(days=1)
    bars.loc[203:, "volume"] = 10
    for i, price in enumerate(prices, 203):
        bars.loc[i, ["open", "close", "high", "low"]] = [price, price, price+1, price-1]
    config = ExecutionConfig(model="fixed", fixed_bps=100, maker_fee_bps=2, taker_fee_bps=10)
    result = replay(bars, SETUP, execution=config)
    fills = result.trades
    assert fills.quantity.tolist() == [1]*4
    assert fills.liquidity.tolist() == ["maker","maker","taker","taker"]
    expected = [*prices[:2], prices[2]*(1-side*.01), prices[3]*(1-side*.01)]
    assert fills.price.tolist() == pytest.approx(expected)
    fees = sum(expected[:2])*.0002 + sum(expected[2:])*.001
    net = side*(sum(expected[2:])-sum(expected[:2]))-fees
    assert result.final_cash == pytest.approx(10000+net)
    assert result.journal["trades"][0]["net"] == pytest.approx(net)
    truncated = replay(bars.iloc[:-1], SETUP, execution=config)
    assert len(truncated.trades) == 3
    assert truncated.final_equity == pytest.approx(truncated.final_cash+side*(prices[2]-prices[0]))
