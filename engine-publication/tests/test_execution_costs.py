import pandas as pd
import pytest

from autobacktest.engine import BacktestEngine
from autobacktest.execution import ExecutionConfig
from autobacktest.rule_strategy import DescribedStrategy


def bars():
    ts = pd.date_range("2024-01-01", periods=185, freq="D", tz="UTC")
    return pd.DataFrame(dict(timestamp=ts, open=100., close=100., low=98., high=102., volume=100.))


class Targets:
    def __init__(self, initial):
        self.initial = initial

    def generate_signals(self, frame):
        initial = self.initial[:len(frame)]
        return pd.Series(initial + [0]*(len(frame)-len(initial)), index=frame.index)


def test_hand_computed_impact_and_single_fee():
    costs = ExecutionConfig(participation=.05, maker_fee_bps=2, taker_fee_bps=10,
                            spread_bps=20, range_fraction=.1, impact_bps=100)
    frame = bars()
    frame.loc[0, "volume"] = 400
    frame.loc[1, "volume"] = 80
    # 4 units, half spread 10 bps, prior range 40 bps, sqrt(4/400)*100 = 10 bps.
    result = BacktestEngine(initial_cash=1000, execution=costs).run(frame, Targets([1]))
    buy, sell = result.trades.itertuples(index=False)
    assert buy.price == pytest.approx(100.60)
    assert buy.quantity == 4
    assert buy.fee == pytest.approx(.4024)
    # On exit ADV = (400 + 80)/2, prior range is still 4%.
    sale = 100*(1-.005-.01*(4/240)**.5)
    assert sell.price == pytest.approx(sale)
    assert result.final_cash == pytest.approx(1000-402.4-.4024+4*sale*.999)
    assert result.journal["execution"] == costs.provenance()
    maker = costs.fill(buy.timestamp, 100., -1, 4., "maker", (0.04, 400))
    assert (maker["price"], maker["fee"], maker["slippage"]) == (100., .08, 0.)


def test_partial_fills_share_cash_and_reconcile_one_campaign():
    frame = bars()
    frame.loc[1:6, "volume"] = [20, 0, 40, 20, 20, 20]
    frame.loc[4:, ["open","close","low","high"]] += 10
    config = ExecutionConfig(model="fixed", participation=.05, taker_fee_bps=100, fixed_bps=0)
    result = BacktestEngine(initial_cash=1000, execution=config).run(frame, Targets([1,1,1]))
    assert result.trades.quantity.tolist() == [1,2,1,1,1]
    assert result.trades.side.tolist() == ["buy","buy","sell","sell","sell"]
    assert result.equity_curve.cash.iloc[1:7].tolist() == pytest.approx([899,899,697,805.9,914.8,1023.7])
    trade, = result.journal["trades"]
    assert [trade[k] for k in ("qty","buy","sell","gross","fees","net")] == pytest.approx(
        [3,100,110,30,6.3,23.7])
    assert sum(day["realized_gross"] for day in result.journal["daily"]) == 30


def test_impact_buy_sizing_and_rule_uses_actual_entry():
    frame = bars().head(4)
    config = ExecutionConfig(impact_bps=100, range_fraction=0, spread_bps=0, taker_fee_bps=0)
    # One unit costs 100.10. A 0.05% close stop fires at the unchanged close.
    rule = DescribedStrategy("test","close above 0","",.05,0)
    result = BacktestEngine(initial_cash=100.10, execution=config, diagnostic=True).run(frame, rule)
    assert result.trades.side.tolist()[:2] == ["buy","sell"]
    assert result.trades.quantity.iloc[:2].tolist() == pytest.approx([1,1])
    assert result.equity_curve.cash.iloc[1] == pytest.approx(0)


@pytest.mark.parametrize("kwargs", [dict(participation=.01), dict(model="other"), dict(maker_fee_bps=-1),
                                     dict(range_fraction=-1), dict(adv_days=0)])
def test_invalid_cost_configuration(kwargs):
    with pytest.raises(ValueError):
        ExecutionConfig(**kwargs)


def test_missing_adv_defers_taker_fill():
    frame = bars().head(4)
    single = BacktestEngine(execution=ExecutionConfig(), diagnostic=True).run(frame.head(1), Targets([1]))
    assert single.trades.empty
    frame.loc[0, "volume"] = 0
    result = BacktestEngine(execution=ExecutionConfig(), diagnostic=True).run(frame, Targets([1,1]))
    assert result.trades.timestamp.tolist() == frame.timestamp.iloc[2:].tolist()


def test_intraday_adv_uses_only_complete_prior_days():
    ts = pd.date_range("2024-01-01 12:00", periods=36, freq="h", tz="UTC")
    frame = pd.DataFrame(dict(timestamp=ts, open=100., close=100., low=99., high=101., volume=2.))
    extra = frame.tail(1).copy()
    extra["timestamp"] += pd.Timedelta(hours=1)
    extra["volume"] = 1000.
    history = ExecutionConfig().history(pd.concat([frame, extra], ignore_index=True))
    assert pd.isna(history[12][1])
    assert history[-1] == pytest.approx((.02, 48.))
