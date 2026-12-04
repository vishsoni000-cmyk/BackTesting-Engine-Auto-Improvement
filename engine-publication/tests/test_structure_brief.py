import numpy as np
import pandas as pd
import pytest
from autobacktest.structure_brief import (
    StructureSetup,matches_structure,replay,split_brief,structural_break,
    swings,unmatched_instructions,wave_target,
)


def test_glossary_cannot_trigger_setup():
    glossary="Core Setup Components\nCHOCH, FVG, retest, limit entry.\n"
    text=glossary+"Entry Conditions\nBuy when close above VWAP."
    assert split_brief(text)[1]=="Buy when close above VWAP."
    assert not matches_structure(text)
    text+="\nAfter CHOCH place a limit order on an FVG retest."
    assert matches_structure(text)
    assert unmatched_instructions(split_brief(text)[1])==["Buy when close above VWAP."]


def test_delayed_pivot_and_confirmed_shift():
    prices=[2,3,6,4,2]
    assert not swings(prices,3,True) and swings(prices,4,True)
    assert structural_break(1,[(2,110),(5,105)],[(1,99),(4,98)],7,[0]*6+[104,106])==105
    assert structural_break(-1,[(1,101),(4,103)],[(2,90),(5,95)],7,[0]*6+[96,94])==95


def test_wave_four_target():
    prices=[120,110,115,95,102,90]
    pivots=[(1 if i%2==0 else -1,i,px) for i,px in enumerate(prices)]
    assert wave_target(pivots,1)==102
    pivots[4]=(1,4,113)
    assert wave_target(pivots,1) is None


def test_full_replay_cash_and_r_reconcile():
    rng=np.random.default_rng(19)
    n=24*200
    op=np.exp(5+np.r_[0,np.cumsum(rng.normal(0,.008,n-1))])
    cl=np.r_[op[1:],op[-1]]
    bars=pd.DataFrame(dict(timestamp=pd.date_range("2025-01-01",periods=n,freq="h",tz="UTC"),
                           open=op,close=cl,high=np.maximum(op,cl)*(1+rng.uniform(0,.001,n)),
                           low=np.minimum(op,cl)*(1-rng.uniform(0,.001,n)),volume=10))
    r=replay(bars,StructureSetup(minutes=60,ny_only=False))
    trades=r.journal["trades"]
    assert {"Long","Short"}=={t["tag"] for t in trades}
    assert sum(t["net"] for t in trades)==pytest.approx(r.final_cash-r.initial_cash)
    for t in trades:
        assert t["R"]==pytest.approx(t["net"]/(t["qty"]*abs(t["buy"]-t["stop"])))
    assert r.trades.fee.sum()==pytest.approx(sum(t["fees"] for t in trades))
