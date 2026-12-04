import numpy as np
from squeeze_backtest import market_exit, improvements

def test_direction_and_15_minute_exit():
    bars=np.array([[100,101,99.5,100.5],[100.5,102,100,101],[101,103,100,102]])
    assert market_exit(bars,1,1)==(2,102,"15m horizon")
    assert market_exit(bars,-1,1)==(0,101,"stop")

def test_adverse_gap_exits_at_open():
    bars=np.array([[100,101,99.5,100],[97,100,96,98],[98,100,97,99]])
    assert market_exit(bars,1,1)==(1,97,"stop")

def test_plan_handles_unknown_burst_coverage():
    payload=dict(coverage_days=0,scored=0,bursts=0,metrics=[],portfolios=[
        dict(strategy="All detector alerts",cost=k,trades=0,gross=0,net=0) for k in [1,2]])
    plans=improvements(payload)
    assert "0 archive days" in plans[0]["evidence"]
    assert all(len(p["steps"])>=4 for p in plans)
