"""Phase 1 prefix and ledger invariants over distinct volatile spot paths."""
import numpy as np
import pandas as pd
import pytest

from autobacktest.engine import BacktestEngine
from autobacktest.rule_strategy import DescribedStrategy
from autobacktest.strategies import EMACrossover


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("factory", [
    EMACrossover,
    lambda: DescribedStrategy("breakout", "close above previous hour high", "", 1, 2),
])
def test_future_prices_cannot_change_prior_fills_or_accounting(seed, factory):
    rng = np.random.default_rng(seed)
    size = 384
    prices = 100 * np.exp(rng.normal(0, .01, size + 1).cumsum())
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=size, freq="5min", tz="UTC"),
        "open": prices[:-1], "close": prices[1:],
        "high": np.maximum(prices[:-1], prices[1:]) * 1.001,
        "low": np.minimum(prices[:-1], prices[1:]) * .999,
        "volume": 100.,
    })
    engine = BacktestEngine(diagnostic=True)
    result = engine.run(bars, factory())
    cutoff = size // 2
    reversed_future = bars.copy()
    for field in ["open", "high", "low", "close"]:
        reversed_future.loc[cutoff:, field] = bars.loc[cutoff:, field].to_numpy()[::-1]
    expected = result.trades[result.trades.timestamp < bars.timestamp.iloc[cutoff]]
    assert len(expected) >= 2
    for sample in (bars.iloc[:cutoff], reversed_future):
        replay = engine.run(sample, factory())
        early = replay.trades[replay.trades.timestamp < bars.timestamp.iloc[cutoff]]
        pd.testing.assert_frame_equal(early, expected)
        pd.testing.assert_frame_equal(replay.equity_curve.iloc[:cutoff], result.equity_curve.iloc[:cutoff])

    fills = result.trades.set_index("timestamp")
    signed = fills.quantity.where(fills.side.eq("buy"), -fills.quantity)
    curve = result.equity_curve.set_index("timestamp")
    qty = signed.reindex(curve.index, fill_value=0).cumsum()
    cash = engine.initial_cash + (-signed * fills.price - fills.fee).reindex(curve.index, fill_value=0).cumsum()
    np.testing.assert_allclose(qty, curve.quantity, atol=1e-10)
    np.testing.assert_allclose(cash, curve.cash, atol=1e-8)
    np.testing.assert_allclose(cash + qty * curve.close, curve.equity)
    assert curve.cash.min() >= 0.
