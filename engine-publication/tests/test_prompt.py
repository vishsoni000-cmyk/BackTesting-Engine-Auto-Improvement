import pandas as pd
import pytest
from autobacktest.prompt import EXAMPLE,translate


def test_prompt_generates_working_strategy():
    spec=translate(EXAMPLE.replace("crosses above","crossess above"))
    assert spec.entry=="close crosses above ema(20) and rsi(14) is above 50"
    assert (spec.stop,spec.target,spec.trail)==(1,2,.75)
    assert spec.repairs
    module={}
    exec(spec.python(),module)
    bars=pd.DataFrame(dict(timestamp=pd.date_range("2025-01-01",periods=200,tz="UTC"),
                           open=100.,high=102.,low=98.,close=100.,volume=10.))
    assert module["backtest"](bars).final_equity==10000


@pytest.mark.parametrize("text",[
    "Buy when close above RSI(1). Stop loss 1%. Take profit 2%.",
    "Buy when close above VWAP. Stop loss 1%. Stop loss 3%. Take profit 2%.",
    "Buy when close above VWAP. Take profit 2%.",
    "Buy when momentum looks good. Stop loss 1%. Take profit 2%.",
    "Buy when close above VWAP. Stop loss 1%. Take profit 2%. Short the market on Fridays.",
])
def test_ambiguous_or_invalid_instructions_are_visible(text):
    with pytest.raises(ValueError):
        translate(text)
