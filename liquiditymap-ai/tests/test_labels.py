import numpy as np
from labels import outcome

def test_mirror_and_conservative_order():
    high=np.array([100.,102.3,101.,99.,100.])
    low=np.array([99.,101.,98.9,98.,99.])
    close=np.array([100.,101.8,99.,98.5,99.5])
    # Level 102, ATR 2: sweep at 102.2, reclaim under 102, target at 99.
    assert outcome(high,low,close,0,102,2,1,2,2)[:4]==(1,1,1,1)
    assert outcome(-low,-high,-close,0,-102,2,-1,2,2)[:4]==(1,1,1,1)
    high[2]=104.
    assert outcome(high,low,close,0,102,2,1,2,2)[1]==0
    assert outcome(high,low,close,1,102,2,1,2,2) is None
    assert outcome(high,low,close,0,110,2,1,2,2)[0]==0
