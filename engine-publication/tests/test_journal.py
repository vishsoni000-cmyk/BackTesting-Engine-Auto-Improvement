import pandas as pd
import pytest

from autobacktest.engine import BacktestEngine
from autobacktest.journal import write_journal


class Planned:
    def generate_signals(self,data):
        targets=pd.Series(0,index=data.index)
        targets.iloc[0]=1
        targets.loc[data.timestamp.eq(pd.Timestamp("2024-06-29", tz="UTC"))]=1
        return targets

    def entry_plan(self,previous,fill):
        return dict(stop=fill-10,target=fill+20,tag="test")


def sample():
    ts=pd.date_range("2024-01-01","2024-07-01",inclusive="left",freq="D",tz="UTC")
    return pd.DataFrame(dict(timestamp=ts,open=100.,high=103.,low=98.,close=101.,volume=10.))


def test_six_month_boundary_and_missing_bar():
    bars=sample()
    engine=BacktestEngine()
    with pytest.raises(ValueError,match="six calendar"):
        engine.run(bars.iloc[:-1],Planned())
    with pytest.raises(ValueError,match="uninterrupted"):
        engine.run(bars.drop(index=42),Planned())
    result=engine.run(bars,Planned())
    journal=result.journal
    t=journal["trades"][0]
    assert t["planned_R"]==pytest.approx(2)
    assert t["R"]==pytest.approx(t["net"]/(10*t["qty"]))
    assert t["mfe"]==pytest.approx((103-t["buy"])*t["qty"])
    m=journal["metrics"]["Account"]
    assert m["Open net P&L"]+t["net"]==pytest.approx(result.final_equity-10000)
    assert sum(d["change"] for d in journal["daily"])==pytest.approx(m["Net P&L"])


def test_no_trades_and_diagnostic_publication(tmp_path):
    class Flat:
        def generate_signals(self,data):
            return pd.Series(0,index=data.index)
    bars=sample()
    result=BacktestEngine().run(bars,Flat())
    write_journal(tmp_path/"report.html",[("TEST",result)])
    assert result.journal["metrics"]["Trade outcomes"]["Closed trades"]==0
    tiny=BacktestEngine(diagnostic=True).run(bars.head(),Flat())
    with pytest.raises(ValueError,match="research"):
        write_journal(tmp_path/"other.html",[("TEST",tiny)])
