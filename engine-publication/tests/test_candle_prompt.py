import pandas as pd
import pytest

from autobacktest.prompt import translate
from autobacktest.rule_strategy import conditions, evaluate


@pytest.mark.parametrize(("phrase", "expected"), [
    ("bullish engulfing", [False, True, False]),
    ("bearish engulfing", [False, False, False]),
    ("inside bar", [False, False, False]),
    ("bullish FVG", [False, False, True]),
    ("previous low sweep and reclaim", [False, True, False]),
])
def test_named_patterns_use_only_completed_candles(phrase, expected):
    bars = pd.DataFrame({
        "open": [10, 8, 14], "close": [9, 12, 13],
        "low": [8, 7, 12], "high": [11, 13, 15],
    })
    spec = translate(f"Buy when {phrase}. Stop loss 1%. Target 2R.")
    parsed = conditions(spec.entry)
    assert evaluate(parsed, bars).tolist() == expected
    assert evaluate(parsed, bars.iloc[:2]).tolist() == expected[:2]


def test_unimplemented_filter_cannot_disappear_from_pattern():
    with pytest.raises(ValueError, match="entry rule"):
        translate("Buy when bullish FVG and an institutional order block holds. Stop loss 1%. Target 2R.")
