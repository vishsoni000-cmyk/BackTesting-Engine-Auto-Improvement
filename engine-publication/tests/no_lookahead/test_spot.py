import pandas as pd
import pytest

from autobacktest.engine import BacktestEngine
from autobacktest.file_import import UploadedTargets
from autobacktest.rule_strategy import DescribedStrategy
from autobacktest.strategies import EMACrossover


def uploaded(bars):
    return UploadedTargets(
        "close direction", bars.assign(signal=(bars.close > bars.open).astype(int))
    )


@pytest.fixture(
    params=[
        pytest.param(lambda bars: EMACrossover(), id="ema"),
        pytest.param(
            lambda bars: DescribedStrategy("breakout", "close above previous hour high", "", 1, 2),
            id="described",
        ),
        pytest.param(uploaded, id="uploaded"),
    ]
)
def strategy(request):
    return request.param


@pytest.mark.parametrize("cut", [127, 204])
def test_truncation_preserves_trades(make_bars, strategy, cut):
    bars = make_bars()
    engine = BacktestEngine(diagnostic=True)
    prefix = bars.iloc[:cut]
    full = engine.run(bars, strategy(bars)).trades
    expected = full.loc[full.timestamp < bars.timestamp.iloc[cut]]
    assert set(expected.side) == {"buy", "sell"}
    pd.testing.assert_frame_equal(
        engine.run(prefix, strategy(prefix)).trades, expected, check_exact=True
    )


@pytest.mark.parametrize("cut,seed", [(127, 9301), (204, 782)])
def test_random_future_preserves_decisions(make_bars, change_future, strategy, cut, seed):
    bars = make_bars()
    alternative = change_future(bars, cut, seed)
    expected = strategy(bars).generate_signals(bars).iloc[:cut]
    assert expected.nunique() == 2
    actual = strategy(alternative).generate_signals(alternative).iloc[:cut]
    pd.testing.assert_series_equal(actual, expected, check_exact=True)
