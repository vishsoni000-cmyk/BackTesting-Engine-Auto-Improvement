import numpy as np
import pandas as pd
import pytest

from autobacktest.engine import BacktestEngine
from autobacktest.prompt import translate
from autobacktest.rule_strategy import DescribedStrategy


PROMPT = ("buy when market is above prev one hour high exit before the next hour opens "
          "and stop loss the entry hour candle low and no target")


def strategy(text=PROMPT):
    spec = translate(text)
    return DescribedStrategy("Hourly breakout", spec.entry, spec.exit, spec.stop, spec.target,
                             entry_hour_low=spec.entry_hour_low, hour_exit=spec.hour_exit)


@pytest.mark.parametrize("text", [PROMPT,
    "Enter long if price above the high of the prior hour. Sell before this hour ends. "
    "Stop loss at the low of the entry hour. Without a profit target."])
def test_hourly_intent_and_fills(text):
    stamps = pd.date_range("2025-01-01", periods=36, freq="5min", tz="UTC")
    px = np.repeat([100., 105., 110.], 12)
    bars = pd.DataFrame(dict(timestamp=stamps, open=px, close=px, high=px+1, low=px-1, volume=1000.))
    sim = BacktestEngine(diagnostic=True)
    rule = strategy(text)
    result = sim.run(bars, rule)
    assert list(result.trades.timestamp) == list(stamps[[13,23,25,35]])
    assert rule.entry_plan(bars.set_index("timestamp").iloc[12], 105.) == dict(stop=104., target=None)
    cut = 19
    changed = bars.copy()
    changed.loc[cut:, ["open","close","high","low"]] *= 0.6
    for data in [bars.iloc[:cut], changed]:
        rerun = sim.run(data, strategy(text))
        pd.testing.assert_frame_equal(result.equity_curve.iloc[:cut], rerun.equity_curve.iloc[:cut])
    ledger = result.trades.set_index("timestamp")
    signed = ledger.quantity.where(ledger.side=="buy",-ledger.quantity)
    quantity = signed.reindex(stamps,fill_value=0).cumsum()
    cash = sim.initial_cash + (-signed*ledger.price-ledger.fee).reindex(stamps,fill_value=0).cumsum()
    np.testing.assert_allclose(cash+quantity*px, result.equity_curve.equity)
    assert result.equity_curve.cash.min()>=0
