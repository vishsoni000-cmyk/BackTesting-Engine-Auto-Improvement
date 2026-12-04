import numpy as np
import pandas as pd

from strategy_lab import FEATURES, filtered, learn, passes, signals, simulate


def test_stops_and_opening_gaps():
    path = np.array([[100,121,89,99]])
    assert simulate(path,1,10,2)[1:3] == (90,"stop")
    gap = np.array([[100,103,96,99],[85,120,84,110]])
    assert simulate(gap,1,10,2)[1:3] == (85,"gap_stop")
    assert simulate(np.array([[100,103,96,99],[75,115,74,110]]),-1,10,2)[1:3] == (80,"target")


def test_critic_learns_and_requires_positive_validation():
    rows = [dict.fromkeys(FEATURES,i) | {"R":-1 if i<50 else 1} for i in range(100)]
    model,leaf,why = learn(rows)
    assert "training" in why and filtered(rows,model,leaf)==rows[50:]
    baseline=dict(trades=50,expectancy_R=-0.2,net_usdt=-10,profit_factor=0.8)
    assert not passes(baseline,dict(baseline,expectancy_R=-0.1),30)
    assert passes(baseline,dict(baseline,expectancy_R=0.1,net_usdt=20,profit_factor=1.5),30)


def test_signals_invariant_to_future_bars():
    rng=np.random.default_rng(42)
    dates=pd.date_range("2025-01-01",periods=600,freq="5min",tz="UTC")
    prices=100+rng.normal(size=len(dates)).cumsum()
    b=pd.DataFrame(dict(open=prices,high=prices+1,low=prices-1,close=prices,volume=2),index=dates)
    prefix=signals(b.iloc[:399])
    assert len(prefix)>0
    pd.testing.assert_frame_equal(prefix,signals(b).loc[prefix.index])
