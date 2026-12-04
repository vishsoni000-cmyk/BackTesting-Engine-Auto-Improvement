import numpy as np
import pandas as pd
from squeeze_monitor import evidence,stage,event_notional

def test_sides_and_causal_inputs():
    ts=pd.date_range("2026-11-01",periods=72,freq="5min",tz="UTC")
    v=np.arange(72,dtype=float)
    bars=pd.DataFrame(dict(close=100+v,oi=200-v,volume=100+v,taker_buy_base=80+v,
                           high=101+v,low=99+v,funding=-.0001),index=ts)
    short=evidence(bars,"short")
    long=evidence(bars,"long")
    assert short.iloc[-1].funding_pressure==1 and short.iloc[-1].move_atr>0
    assert long.iloc[-1].move_atr==-short.iloc[-1].move_atr
    pd.testing.assert_frame_equal(short.iloc[:-1],evidence(bars.iloc[:-1],"short"))
    x=short.iloc[-1].copy()
    x.volume_ratio=2
    assert stage(x,.5,.2,500).startswith("Squeeze in progress")
    assert stage(x,.5,.2,0).startswith("Possible")
    x.oi_build=2
    x.oi_change=.3
    assert stage(x,.5,.2,0)=="Developing squeeze watch"

def test_forced_order_side_and_value():
    e=pd.DataFrame(dict(ts=[1,2],side=["BUY","SELL"],avg_price=[100,101],filled_qty=[2,3]))
    assert event_notional(e,"short").sum()==200
    assert event_notional(e,"long").sum()==303
