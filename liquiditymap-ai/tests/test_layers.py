import numpy as np
import pandas as pd
from structure import Structure
from options_layer import summarize
from features import atr

def test_pivot_confirmation_equal_highs_and_gap():
    h=[1,2,3,4,5,10,5,4,3,2,1,3,5,10.1,5,3,1]
    s=Structure()
    history=[]
    for t,x in zip(pd.date_range("2026-01-01",periods=len(h),freq="5min",tz="UTC"),h):
        history.append([(l.price,l.fractal,l.stacked) for l in s.update(t,x,0,1) if l.kind=="swing_high"])
    assert history[7]==[] and history[8]==[(10,3,1)] and history[10]==[(10,5,1)]
    assert history[-1][0]==(10.05,5,2)
    s=Structure()
    t=pd.Timestamp("2026-01-01",tz="UTC")
    for hi,lo in [(10,9),(12,10),(14,12)]:
        levels=s.update(t,hi,lo,1)
    assert any(x.kind=="bull_fvg" and x.price==10 for x in levels)
    assert not any(x.kind=="bull_fvg" for x in s.update(t,12,10,1))

def test_options_units_and_missing_flip():
    c=pd.DataFrame(dict(spot=[100,100],available_at=[0,0],expiry=[86400000]*2,
                        oi=[10,2],kind=["call","put"],gamma=[.02,.02],strike=[100,100],iv=[50,50]))
    result=summarize(c)
    assert result["by_strike"].gex.iloc[0]==16
    assert result["walls"]==[100] and np.isnan(result["flip"])

def test_atr_and_prefix():
    bars=pd.DataFrame({"high":[101.]*20,"low":[99.]*20,"close":[100.]*20})
    assert atr(bars).iloc[-1]==2
    assert (103-bars.close.iloc[-1])/atr(bars).iloc[-1]==1.5
    pd.testing.assert_series_equal(atr(bars).iloc[:15],atr(bars.iloc[:15]))
