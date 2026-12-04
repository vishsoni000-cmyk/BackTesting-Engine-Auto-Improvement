import numpy as np
import pandas as pd
import pytest

from autobacktest import fvg_replay
from autobacktest.prompt import translate


def test_two_explicit_fvg_rules_preserve_each_stop_and_target():
    text = ("buy when close below previous day low and then break out of a negative FVG "
            "Stop loss 0.1% below the previous day low and Target 3R\n"
            "short sell when close above previous day high and then break down of a positive FVG "
            "Stop loss 0.2% above the previous day high and Target 4R")
    long_rule, short_rule = fvg_replay.parse_english_rules(text)
    assert (long_rule.stop_buffer_pct,long_rule.target_r)==(.1,3)
    assert short_rule==fvg_replay.ShortRisk(.2,4)
    with pytest.raises(ValueError,match="short rule"):
        fvg_replay.parse_english_rules(text+" only during London hours")


def test_break_dow_wording_with_half_percent_stops():
    text = ("Buy when close below previous day low and then break out of negative FVG Stop Loss 0.5% below previous day low and target 3R\n"
            "Short Sell when close above previous day high and then break dow of positive FVG Stop Loss 0.5% above previous day high and target 3R")
    long_rule, short_rule = fvg_replay.parse_english_rules(text)
    assert (long_rule.stop_buffer_pct, long_rule.target_r) == (.5, 3)
    assert short_rule == fvg_replay.ShortRisk(.5, 3)


def test_signed_fills_share_capital_and_reconcile(monkeypatch):
    bars = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=185, tz="UTC"),
                         "open": 100., "high": 102., "low": 98., "close": 100.})
    bars["volume"] = 1000.
    bars.loc[3, ["low","close"]] = [96., 97.]
    bars.loc[4, "open"] = 97.
    bars.loc[7, ["low","close"]] = [88., 89.]
    bars.loc[8, ["low","open"]] = [88., 89.]
    def signals(bars, side):
        return pd.Series(np.arange(len(bars)) == (2 if side==1 else 6),dtype=int)
    monkeypatch.setattr(fvg_replay,"day_low_then_gap_break",signals)
    spec = translate("Buy when closing below previous day low and break out of negative FVG. "
                     "Stop loss below 0.1% from previous day low and target 3R.")
    result = fvg_replay.replay_both(bars,spec,10000,10,5)
    assert result.trades.side.tolist() == ["buy","sell","sell","buy"]
    first, second = result.journal["trades"]
    assert first["net"] < 0 < second["net"]
    assert second["tag"] == "Short" and second["stop"] == pytest.approx(102*1.001)
    assert second["qty"]*second["entry_price"]*1.001 == pytest.approx(10000+first["net"])
    assert result.final_equity == pytest.approx(10000+first["net"]+second["net"])
