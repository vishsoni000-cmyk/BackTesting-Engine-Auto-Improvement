import pytest

from spec import StrategySpec, UnsupportedError


@pytest.mark.parametrize(
    ("location", "override"),
    [
        pytest.param("entry", {"side": "sell"}, id="entry-side-sell"),
        pytest.param("spec", {"side": "short"}, id="spec-side-short"),
        pytest.param("entry", {"direction": "sell"}, id="entry-direction-sell"),
        pytest.param("spec", {"direction": "sell"}, id="spec-direction-sell"),
        pytest.param("entry", {"conditions": ["sell when close < open"]}, id="sell-condition"),
        pytest.param("entry", {"conditions": ["short when close < open"]}, id="short-condition"),
    ],
)
def test_unsupported_entry_syntax_is_rejected(location, override):
    values = {
        "instrument": "synthetic",
        "market": "spot",
        "timeframe": "1d",
        "data_range": {"start": "2024-01-01", "end": "2024-01-02"},
        "entry": {"mode": "all", "conditions": [{"left": {"col": "close"}, "op": ">", "right": 10}]},
        "exit": {"sl": 1, "tp": None, "trailing": None, "time_stop": None},
        "sizing": {"fixed_qty": 1},
        "max_positions": 1,
        "session_filter": None,
    }
    values["sources"] = dict.fromkeys(values, "user_stated")
    values["entry"]["side"] = "short"
    spec = StrategySpec.from_dict(values)
    assert spec.entry["side"] == "short"
    assert "entry.side" not in spec.validate().entries

    target = values["entry"] if location == "entry" else values
    target.update(override)

    with pytest.raises(UnsupportedError):
        StrategySpec.from_dict(values)
