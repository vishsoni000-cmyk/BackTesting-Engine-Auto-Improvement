"""Accounting and timing tests for the backtest engine."""

import pandas as pd
import pytest

from autobacktest.engine import BacktestEngine, LookaheadError
from autobacktest.error_memory import ErrorMemory


class FixedSignals:
    def __init__(self, targets):
        self.targets = targets

    def generate_signals(self, data):
        return pd.Series(self.targets[:len(data)], index=data.index, dtype="int8", name="target_position")


def market_data():
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC"),
            "open": [10.0, 12.0, 12.5, 13.0],
            "high": [11.0, 12.5, 13.0, 13.5],
            "low": [9.5, 11.5, 12.0, 12.5],
            "close": [10.5, 12.2, 12.8, 13.2],
            "volume": [100.0] * 4,
        }
    )


def test_next_close_signal_reports_first_differing_bar():
    class NextClose:
        def generate_signals(self, data):
            return data.close.shift(-1).gt(data.close)

    with pytest.raises(LookaheadError, match=r"bar 0 \(2024-01-01 00:00:00"):
        BacktestEngine(diagnostic=True).run(market_data(), NextClose())


def test_later_prefix_can_differ_at_an_earlier_bar():
    checked_lengths = []

    class NextClose:
        def generate_signals(self, data):
            checked_lengths.append(len(data))
            next_close = data.close.shift(-1)
            signals = next_close.gt(data.close)
            signals.iloc[0] = next_close.max() != 12.8
            return signals

    # The 25% prefix agrees, the 50% prefix differs at bar 1,
    # and the 75% prefix differs at bar 0.
    with pytest.raises(LookaheadError, match=r"bar 0 \(2024-01-01 00:00:00"):
        BacktestEngine(diagnostic=True).run(market_data(), NextClose())
    assert checked_lengths == [4, 1, 2, 3]


def test_signals_fill_on_next_candle_with_fees_and_slippage():
    result = BacktestEngine(diagnostic=True, initial_cash=1000, fee_rate=0.01, slippage_rate=0.01).run(
        market_data(), FixedSignals([1, 1, 0, 0])
    )

    assert result.trades["side"].tolist() == ["buy", "sell"]
    assert result.trades["timestamp"].tolist() == [
        pd.Timestamp("2024-01-01 01:00:00", tz="UTC"),
        pd.Timestamp("2024-01-01 03:00:00", tz="UTC"),
    ]
    assert result.trades.iloc[0]["price"] == pytest.approx(12.12)
    assert result.trades.iloc[1]["price"] == pytest.approx(12.87)
    assert (result.trades["fee"] > 0).all()
    assert result.final_cash == pytest.approx(result.final_equity)
    assert result.equity_curve.iloc[0]["position"] == 0
    assert result.equity_curve.iloc[1]["position"] == 1
    assert result.equity_curve.iloc[3]["position"] == 0


def test_flat_strategy_does_not_trade_and_preserves_cash():
    result = BacktestEngine(diagnostic=True, initial_cash=500).run(market_data(), FixedSignals([0, 0, 0, 0]))

    assert result.trades.empty
    assert result.final_cash == 500
    assert result.final_equity == 500
    assert result.total_return_pct == 0


def test_invalid_target_positions_are_rejected():
    with pytest.raises(ValueError, match="0/1"):
        BacktestEngine(diagnostic=True).run(market_data(), FixedSignals([0, 2, 0, 0]))


@pytest.mark.parametrize("kwargs", [{"initial_cash": 0}, {"fee_rate": -0.1}, {"slippage_rate": 1}])
def test_invalid_engine_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        BacktestEngine(diagnostic=True, **kwargs)


def test_repeated_backtest_errors_are_fingerprinted_and_counted(tmp_path):
    memory = ErrorMemory(tmp_path / "errors.json")
    engine = BacktestEngine(diagnostic=True, error_memory=memory)
    strategy = FixedSignals([0, 2, 0, 0])

    for _ in range(2):
        with pytest.raises(ValueError, match="0/1"):
            engine.run(market_data(), strategy)

    records = memory.all_records()
    assert len(records) == 1
    assert records[0]["occurrences"] == 2
    assert records[0]["context"] == "BacktestEngine.run"
