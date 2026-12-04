import pandas as pd

from autobacktest.rule_strategy import timeframe_bars


def test_resample_open_labels_left_closed_and_available_at_close(make_bars):
    bars = make_bars(10)
    # Source rows are stamped at open. At 00:30 the 00:25 row has just closed.
    for count in range(2, len(bars) + 1):
        actual = timeframe_bars(bars.iloc[:count], 15)
        completed = count // 3
        assert list(actual.timestamp) == list(bars.timestamp.iloc[: 3 * completed : 3])
        for i, row in actual.iterrows():
            group = bars.iloc[3 * i : 3 * i + 3]
            assert (row.open, row.high, row.low, row.close, row.volume) == (
                group.open.iloc[0],
                group.high.max(),
                group.low.min(),
                group.close.iloc[-1],
                group.volume.sum(),
            )
            assert row.timestamp + pd.Timedelta(minutes=15) <= bars.timestamp.iloc[
                count - 1
            ] + pd.Timedelta(minutes=5)
    # A left-truncated bucket must also be discarded.
    assert list(timeframe_bars(bars.iloc[1:], 15).timestamp) == list(bars.timestamp.iloc[[3, 6]])
