import numpy as np
import pandas as pd
from modeling import fit_pair,predict,splits

def test_embargo_and_calibration():
    rng=np.random.default_rng(8)
    t=pd.date_range("2026-01-01",periods=1000,freq="h",tz="UTC")
    x=rng.normal(size=len(t))
    sweep=rng.binomial(1,1/(1+np.exp(-x)))
    reversal=np.where(sweep,rng.binomial(1,.45,len(t)),np.nan)
    d=pd.DataFrame(dict(ts=t,label_end=t+pd.Timedelta(hours=4),x=x,sweep=sweep,reverse=reversal))
    for tr,ca,te in splits(d):
        assert tr.label_end.max()+pd.Timedelta(hours=4)<ca.ts.min()
        assert ca.label_end.max()+pd.Timedelta(hours=4)<te.ts.min()
        pair=fit_pair(tr,ca,["x"])
        for p in predict(pair,te,["x"]):
            assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
