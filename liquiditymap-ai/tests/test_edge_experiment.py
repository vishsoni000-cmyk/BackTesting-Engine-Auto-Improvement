import numpy as np
import pandas as pd
import pytest
from edge_experiment import bracket,before,summary
from payoff_experiment import target_for

def test_two_r_stop_first_and_mirror():
    path=np.array([[100,101,99.5,101],[101,102.5,100.5,102]])
    assert bracket(path,1,1)==(1,102,"target")
    assert bracket(200-path[:,[0,2,1,3]],-1,1)==(1,98,"target")
    path[1,2]=98
    assert bracket(path,1,1)==(1,99,"stop")
    path[1,0]=97
    assert bracket(path,1,1)==(1,97,"stop")

def test_cost_adjusted_target_and_depth_availability():
    for sign in (1,-1):
        entry=100;stop=entry-sign*2
        target=target_for(entry,stop,sign,.00065)
        net_gain=sign*(target-entry)-.0002*entry-.00065*target
        assert net_gain==pytest.approx(2*(2+.0002*entry+.00065*stop))
    t=pd.Timestamp("2025-10-01",tz="UTC")
    book=pd.DataFrame(dict(ask_depth=[30,99],bid_depth=[20,88],band_bps=[20,20]),index=[t,t+pd.Timedelta(minutes=1)])
    assert before(book,t,1)==(None,0.)
    assert before(book,t+pd.Timedelta(minutes=1),1)==(30,20)
    assert before(book,t+pd.Timedelta(minutes=4),-1)==(None,0.)

def test_metric_targets_reflect_realized_wins():
    t=[dict(net=x,R=x,reason="target" if x>0 else "stop") for x in [2,2,-1,-1,-1]]
    m=summary(t)
    assert m["win_rate"]==.4 and m["profit_factor"]==pytest.approx(4/3) and m["realized_payoff"]==2
    assert summary([])["profit_factor"] is None
