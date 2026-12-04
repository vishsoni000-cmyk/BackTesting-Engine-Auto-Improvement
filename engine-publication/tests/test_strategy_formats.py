import pandas as pd
import pytest
from autobacktest.broker import broker_review,FEES
from autobacktest.rule_strategy import DescribedStrategy


def test_short_scale_in_rebate_and_cover():
    f=pd.DataFrame(dict(sym="ABC",cy="USD",ordst="Filled",exdate=20261119,
        time=["10:00:00","10:01:00","10:05:00"],exside=["ShortSell","ShortSell","Buy"],
        px=[10,12,9],share=[1,1,2],grosspl=[0,0,4],netpnl=[.01,0,4]))
    for k in FEES:
        f[k]=0.
    f.loc[0,"gwfee"]=-.01
    _,trades,opened=broker_review(f.iloc[::-1])
    t=trades.iloc[0]
    assert opened.empty and t.direction=="Short"
    assert (t.entry_price,t.exit_price,t.hold_seconds)==(11,9,300)
    assert t.net==pytest.approx(4.01)


@pytest.mark.parametrize("closes,trail", [([100,98,98],0),([100,103,103],0),([100,101,100,100],.5)])
def test_close_confirmed_exit(closes,trail):
    bars=pd.DataFrame(dict(close=closes,open=100))
    s=DescribedStrategy("rule","buy when close above 0","",1,2,trail)
    assert s.generate_signals(bars).tolist()[-2]==0


def test_unsupported_rule_rejected():
    with pytest.raises(ValueError,match="Cannot interpret"):
        DescribedStrategy("rule","buy on strong momentum","",1,2)
