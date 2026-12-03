from io import StringIO

import pandas as pd
import pytest

from autobacktest import costs, data
from autobacktest.spec import Condition, StrategySpec, UnsupportedError


def _spec_values():
    values = {
        "instrument": "Example",
        "market": "spot",
        "timeframe": "5m",
        "data_range": {"start": "2025-01-01", "end": "2025-01-02"},
        "entry": {"mode": "all", "conditions": [Condition({"col": "close"}, "cross_above", {"ind": "sma", "n": 20})]},
        "exit": {"sl": 1, "tp": 2, "trailing": None, "time_stop": None},
        "sizing": {"fixed_qty": 1},
        "session_filter": None,
        "max_positions": 1,
    }
    values["sources"] = dict.fromkeys(values, "user_stated")
    return values


def _mock_csv(monkeypatch, timestamps):
    rows = ["timestamp,open,high,low,close,volume"]
    rows.extend(f"2025-01-01 09:{minute}:00,10,12,9,11,{index}"
                for index, minute in enumerate(timestamps))
    read_csv = pd.read_csv
    monkeypatch.setattr(data.pd, "read_csv", lambda path: read_csv(StringIO("\n".join(rows))))


def test_accepts_supported_strategy():
    spec = StrategySpec.from_dict(_spec_values())
    assert spec.validate().entries == {
        "entry.side": "long", "execution.entry": "taker", "execution.exit": "taker",
    }


def test_rejects_unknown_fields_and_unsupported_operators():
    values = _spec_values()
    with pytest.raises(UnsupportedError, match="Unknown spec fields"):
        StrategySpec.from_dict({**values, "leverage": 2})
    with pytest.raises(UnsupportedError, match="Unknown exit fields"):
        StrategySpec(**{**values, "exit": {**values["exit"], "timeout": 3}}).validate()
    values["entry"]["conditions"] = [{"left": {"col": "close"}, "op": "==", "right": 10}]
    with pytest.raises(UnsupportedError, match="Unsupported operator"):
        StrategySpec(**values).validate()


def test_records_default_field_names_and_values():
    values = _spec_values()
    values["sources"].update({"max_positions": "default_assumed", "exit.trailing": "default_assumed"})
    spec = StrategySpec.from_dict(values)
    assert spec.validate().entries == {
        "max_positions": 1, "exit.trailing": None, "entry.side": "long",
        "execution.entry": "taker", "execution.exit": "taker",
    }


def test_reports_gaps_and_enforces_configured_threshold(monkeypatch):
    _mock_csv(monkeypatch, ["00", "05", "10", "20"])
    monkeypatch.setattr(data, "_read_config", lambda: {"max_gap_share": 0.5})
    df, report = data.load_ohlcv("bars.csv")
    assert isinstance(df.index, pd.DatetimeIndex)
    assert report == data.DataQualityReport(4, pd.Timedelta(minutes=5), 1, 1 / 3, 1)
    monkeypatch.setattr(data, "_read_config", lambda: {"max_gap_share": 0.25})
    with pytest.raises(data.DataError, match="Gap share"):
        data.load_ohlcv("bars.csv")


def test_rejects_duplicate_and_out_of_order_timestamps(monkeypatch):
    with monkeypatch.context() as patches:
        _mock_csv(patches, ["00", "00"])
        with pytest.raises(data.DataError, match="Duplicate timestamps"):
            data.load_ohlcv("bars.csv")
    _mock_csv(monkeypatch, ["05", "00"])
    with pytest.raises(data.DataError, match="Timestamps must be increasing"):
        data.load_ohlcv("bars.csv")


def test_cost_itemisation_for_pct_and_ticks(monkeypatch):
    config = costs._read_config()
    config.update(
        brokerage_rate=0.01,
        exchange_charges_rate=0.02,
        transaction_tax_sell_rate=0.03,
        gst_rate=0.20,
        stamp_duty_buy_rate=0.04,
        slippage_mode="pct",
        slippage_value=0.05,
    )
    monkeypatch.setattr(costs, "_read_config", lambda: config)
    trade = {"side": "long", "qty": 2, "entry_price": 100, "exit_price": 150}
    assert costs.net_cost(trade) == pytest.approx({
        "brokerage": 5, "exchange_charges": 10, "transaction_tax": 9,
        "gst": 3, "stamp_duty": 8, "slippage": 25, "fees": 0, "total": 60,
    })
    config.update(slippage_mode="ticks", slippage_value=2)
    assert costs.net_cost({**trade, "tick_size": 0.5})["slippage"] == 4
