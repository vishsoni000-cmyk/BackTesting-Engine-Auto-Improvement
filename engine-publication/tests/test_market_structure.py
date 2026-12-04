import numpy as np
import pandas as pd
import pytest

from autobacktest.prompt import translate
from autobacktest.rule_strategy import operand,timeframe_bars,DescribedStrategy


def sample():
    dates=pd.date_range("2025-05-04",periods=10*288,freq="5min",tz="UTC")
    seq=np.arange(len(dates))+100.
    return pd.DataFrame(dict(timestamp=dates,open=seq,high=seq+1,low=seq-1,close=seq,volume=1.))


@pytest.mark.parametrize("period",["day","week","month","swing"])
def test_previous_level_wording(period):
    spec=translate(f"Buy when closing above prev. {period} high. Stop loss at prev. {period} low and target 3R")
    assert spec.entry==f"close is above previous {period} high"
    assert spec.range_stop==(period,0) and spec.target_r==3


def test_month_with_partial_january_and_leap_february():
    days=pd.date_range("2024-01-07","2024-03-02",tz="UTC")
    bars=pd.DataFrame({"timestamp":days,"high":np.arange(len(days))+3,"low":np.arange(len(days))})
    feb=days.month==2
    for key,expected in [("high",bars.high[feb].max()),("low",bars.low[feb].min())]:
        levels=operand(f"previous month {key}",bars)
        assert levels[feb].isna().all()
        assert levels[days.month==3].eq(expected).all()


def test_swing_is_available_only_at_the_structure_break():
    prices=np.array([12,14,18,14,12,9,11,13,15,11,9,6,8,10,16,17])
    for key,series,expected in [("low",prices,5),("high",40-prices,35)]:
        bars=pd.DataFrame({"high":series+1,"low":series-1,"close":series})
        name=f"previous swing {key}"
        result=operand(name,bars)
        assert result.iloc[:14].isna().all()
        # The close at index 14 equals the pivot wick. Only index 15 breaks it.
        assert pd.isna(result.iat[14]) and result.iat[15]==expected
        pd.testing.assert_series_equal(result.iloc[:-1],operand(name,bars.iloc[:-1]))


@pytest.mark.parametrize(("text","stop"),[
    ("Buy when closing below previous day low and breakout of negative FVG Stop loss at previous day low and target 3R",100.),
    ("buy when closing below previous day low  and break out of negative FVG stop loss below 0.1% from previous day low and target 3R",99.9),
    ("Buy when closing below prev. day low then break out of bearish FVG. Stop loss 0.1% below prev. day low. Target 3R.",99.9),
])
def test_screenshot_two_step_break_and_stop(text,stop):
    spec=translate(text)
    from autobacktest.experiments import build
    bars=pd.DataFrame({"timestamp":pd.date_range("2025-05-01",periods=29,freq="h",tz="UTC"),
                       "high":[105]*24+[102,99,96,99,103],"low":[100]*24+[100,96,93,97,101],
                       "close":[103]*24+[101,97,94,98,102]})
    signal=operand("previous day low setup followed by gap breakout",bars)
    assert signal[signal.eq(1)].index.tolist()==[28]
    strategy=build(spec)
    strategy.prepare_decisions(bars)
    assert strategy.entry_plan(bars.set_index("timestamp").iloc[-1],103)==pytest.approx({"stop":stop,"target":103+3*(103-stop)})
    assert not strategy.accepts_entry(bars.timestamp.iat[-1],99)


def test_levels_require_completed_history():
    b=sample()
    assert operand("previous day high",b).iloc[288]==b.high.iloc[:288].max()
    weekly=operand("previous week low",b)
    assert weekly.iloc[:8*288].isna().all()
    assert weekly.iloc[8*288]==b.low.iloc[288:8*288].min()
    b.loc[6,"high"]=1e6
    assert operand("last 30 minutes high",b).iloc[6]==b.high.iloc[:6].max()
    assert operand("minutes until day end",b).iloc[287]==0


def test_timeframe_reconstruction():
    b=sample()
    res=timeframe_bars(b.iloc[1:10],15)
    assert len(res)==2 and res.iloc[0].open==b.iloc[3].open
    assert res.iloc[0].close==b.iloc[5].close and res.iloc[0].volume==3
    with pytest.raises(ValueError,match="Cannot build"):
        timeframe_bars(b,1)


def test_screenshot_rules_and_risk():
    spec=translate("Buy if the market closes above previous day high on the 5 min time frame stop loss will be the 50% of previous day from low to high, and target will be risk : reward 1:2 and trailing stop will be 0.5R")
    assert (spec.minutes,spec.range_stop,spec.target_r,spec.trail_r)==(5,("day",.5),2,.5)
    s=DescribedStrategy("test",spec.entry,"",1,1,range_stop=spec.range_stop,target_r=2,trail_r=.5)
    b=sample()
    s.generate_signals(b)
    bar=b.set_index("timestamp").iloc[288]
    stop=(b.high.iloc[:288].max()+b.low.iloc[:288].min())/2
    assert s.entry_plan(bar,400)==dict(stop=stop,target=400+2*(400-stop))
    assert not s.accepts_entry(bar.name,stop)
