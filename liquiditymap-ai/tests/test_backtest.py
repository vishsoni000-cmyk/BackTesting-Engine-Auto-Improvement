from types import SimpleNamespace
import numpy as np
import pandas as pd
from backtest import simulate,portfolio

def fixture():
    idx=pd.date_range("2026-01-01",periods=40,freq="5min",tz="UTC")
    bars=pd.DataFrame({"open":100.,"high":100.5,"low":99.5,"close":100.},index=idx)
    signal=SimpleNamespace(ts=idx[0],side=1,level=101.,atr=2.,minutes=5,target=97.,
                           symbol="BTCUSDT",fold=2,kind="swing_high",confluence=1,trend1=0,high_vol=0,
                           p_sweep=.8,p_reverse=.7,p_accept=.2,adj_sweep=.78,adj_reverse=.69,adj_accept=.21,score=.5)
    return bars,signal

def test_future_reclaim_fill_and_adverse_barrier_priority():
    bars,s=fixture()
    bars.iloc[0]=[100,101.5,99.5,100]
    bars.iloc[1]=[100,102,96,100]
    t=simulate(s,bars,"reclaim")
    assert t["entry_time"]==bars.index[1] and t["reason"]=="stop" and t["exit"]==101.7
    f=pd.DataFrame({"payment":[]},index=pd.DatetimeIndex([],tz="UTC"))
    ledger=portfolio([t,t],{"BTCUSDT":f})
    assert len(ledger)==1 and ledger[0]["net"]<ledger[0]["gross"]<0
    assert np.isclose(ledger[0]["equity"],10000+ledger[0]["net"])

def test_acceptance_needs_confirmation_and_next_open():
    bars,s=fixture()
    bars.iloc[0]=[100,103.2,99.8,103.1]
    bars.iloc[1]=[103.1,103.3,102,103.]
    bars.iloc[2]=[103.2,105,100,102]
    t=simulate(s,bars,"acceptance")
    assert t["confirmed"]==bars.index[2] and t["entry"]==103.2
    assert t["direction"]=="long" and t["reason"]=="stop"
    bars.iloc[1]=[103,103.1,99,100]
    assert simulate(s,bars,"acceptance") is None

def test_no_sweep_or_unfilled_retest():
    b,s=fixture()
    assert simulate(s,b,"reclaim") is None
    b.iloc[0]=[100,101.5,99,100]
    assert simulate(s,b,"reclaim") is None
