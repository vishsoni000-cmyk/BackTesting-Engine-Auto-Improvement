import pytest
from autobacktest.execution import Order, bracket_fill


@pytest.mark.parametrize("order,bar,expected", [
    (Order("market", 1), (101,104,98,102), 101),
    (Order("limit", 1, limit=99), (100,104,99,103), None),
    (Order("limit", 1, limit=99), (98,104,97,103), 98),
    (Order("limit", -1, limit=103), (100,104,97,103), 103),
    (Order("stop", -1, stop=99), (97,104,94,102), 97),
    (Order("stop", 1, stop=103), (100,104,94,102), 103),
    (Order("stop-limit", 1, stop=102, limit=103), (100,104,94,102), 102),
])
def test_order_fills(order, bar, expected):
    assert order.match(*bar) == expected
    if expected is not None:
        assert order.match(*bar) is None


def test_stop_limit_remembers_trigger_without_using_pretrigger_low():
    order = Order("stop-limit", 1, stop=103, limit=101)
    assert order.match(100,104,99,104) is None
    assert order.triggered
    assert order.match(102,102,100,101) == 101


@pytest.mark.parametrize("side,stop,target,bar,expected", [
    (1,98,104,(105,106,96,100),("target",105)),
    (1,98,104,(100,106,96,100),("stop",98)),
    (-1,102,96,(95,105,94,100),("target",95)),
    (1,98,104,(100,104,99,103),None),
])
def test_bracket_ordering(side,stop,target,bar,expected):
    assert bracket_fill(side,stop,target,*bar) == expected

def test_one_minute_execution_after_signal_closes():
    import pandas as pd
    from autobacktest.execution import replay_order
    ts = pd.date_range("2025-01-01", periods=7, freq="min", tz="UTC")
    bars = pd.DataFrame(dict(timestamp=ts, open=100., high=102., low=[96]*5+[99,97], close=100., volume=10.))
    assert replay_order(Order("limit",1,limit=98), bars, ts[5]) == (ts[6],98)
