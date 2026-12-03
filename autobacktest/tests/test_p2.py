import json
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd
import pytest
import yaml


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from engine import run_backtest
from indicators import evaluate_signals
from metrics import compute_metrics, sample_gate, write_metrics
from spec import Condition, StrategySpec, UnsupportedError


def _spec(*, conditions=None, stop=8, target=8):
    fields = {
        "instrument": "TEST",
        "market": "spot",
        "timeframe": "1h",
        "data_range": {"start": "2024-01-01", "end": "2024-01-02"},
        "entry": {
            "conditions": conditions or [Condition({"col": "volume"}, ">", 0)],
            "mode": "all",
        },
        "exit": {"sl": stop, "tp": target, "trailing": None, "time_stop": None},
        "sizing": {"fixed_qty": 2},
        "session_filter": None,
        "max_positions": 1,
    }
    return StrategySpec.from_dict(dict(fields, sources=dict.fromkeys(fields, "user_stated")))


def _bars(rows):
    return pd.DataFrame(
        rows, columns=["open", "high", "low", "close", "volume"],
        index=pd.date_range("2024-01-01 09:00", periods=len(rows), freq="h"),
    )


def _costs():
    return yaml.safe_load((PROJECT / "config" / "costs.yaml").read_text(encoding="utf-8"))


def test_short_entry_uses_next_open_and_rejects_unsupported_entry_rules():
    spec = _spec()
    bars = _bars([(100, 100, 100, 100, 1), (104, 105, 96, 96, 0)])
    costs = _costs()
    short = replace(spec, entry={**spec.entry, "side": "short"})
    trades, _ = run_backtest(short, bars, costs, initial_capital=1000)
    trade = trades.iloc[0]
    assert trade["side"] == "short"
    assert trade["entry_time"] == bars.index[1]
    assert trade["entry"] == 104
    assert trade["exit"] == 96
    assert trade["gross_pnl"] == 16

    for field, value in (("side", "short"), ("action", "sell")):
        condition = {**vars(spec.entry["conditions"][0]), field: value}
        entries = (
            {**spec.entry, field: "sell"},
            {**spec.entry, "conditions": [condition]},
            {**spec.entry, "conditions": [value]},
            {**spec.entry, "conditions": value},
            value,
        )
        for entry in entries:
            unsupported = replace(spec, entry=entry)
            with pytest.raises(UnsupportedError):
                run_backtest(unsupported, bars, costs, initial_capital=1000)
            with pytest.raises(UnsupportedError):
                evaluate_signals(unsupported, bars)


def test_future_bars_do_not_change_past_signals():
    closes = [96, 104, 96, 112, 88, 120, 80, 128] * 4
    bars = _bars([(price, price + 2, price - 2, price, 1) for price in closes])
    thresholds = {"atr": 14, "rsi": 60, "lowest": 90}
    for name in ("sma", "ema", "rsi", "atr", "highest", "lowest", "prev", "vwap"):
        indicator = {"ind": name} if name == "vwap" else {"ind": name, "n": 2}
        condition = Condition(indicator, ">", thresholds.get(name, 100))
        spec = _spec(conditions=[condition])
        full = evaluate_signals(spec, bars)
        assert full.any()
        assert not full.all()
        for t in range(len(bars) - 1):
            prefix = bars.iloc[:t + 1]
            pd.testing.assert_series_equal(
                full.iloc[:t + 1],
                evaluate_signals(spec, prefix),
                obj=f"{name} signals through bar {t}",
            )

    spec = _spec(conditions=[Condition({"col": "close"}, "cross_above", 100)])
    full = evaluate_signals(spec, bars)
    assert full.tolist() == [False, True] * (len(bars) // 2)
    pd.testing.assert_series_equal(full.iloc[:6], evaluate_signals(spec, bars.iloc[:6]))


def test_three_trades_match_hand_computed_net_pnl():
    bars = _bars([
        (80, 80, 80, 80, 1),
        (96, 104, 95, 100, 0),
        (80, 80, 80, 80, 1),
        (104, 105, 96, 100, 0),
        (80, 80, 80, 80, 1),
        (112, 120, 111, 116, 0),
    ])
    costs = _costs()
    costs["brokerage_rate"] = 0.125
    trades, curve = run_backtest(_spec(), bars, costs, initial_capital=1000)

    assert trades["entry_time"].tolist() == bars.index[[1, 3, 5]].tolist()
    assert trades["gross_pnl"].tolist() == [16, -16, 16]
    assert [item["total"] for item in trades["cost_items"]] == [50, 50, 58]
    assert trades["net_pnl"].tolist() == [-34, -66, -42]
    assert trades["net_pnl"].sum() == -142
    assert curve["equity"].iloc[-1] == 858


def test_same_bar_stop_and_target_fill_at_stop():
    entry_bar = (96, 96, 96, 96, 1)
    cases = (
        [entry_bar, (100, 112, 88, 101, 0)],
        [entry_bar, (100, 102, 98, 101, 0), (110, 112, 88, 101, 0)],
    )
    for rows in cases:
        bars = _bars(rows)
        trades, _ = run_backtest(_spec(), bars, _costs(), initial_capital=1000)

        assert len(trades) == 1
        trade = trades.iloc[0]
        assert trade["entry_time"] == bars.index[1]
        assert trade["exit_time"] == bars.index[-1]
        assert trade["exit_reason"] == "sl"
        assert trade["exit"] == 92
        assert trade["gross_pnl"] == -16


def test_open_trade_is_reported_separately_from_closed_metrics():
    bars = _bars([
        (100, 100, 100, 100, 1),
        (100, 108, 100, 108, 1),
        (100, 100, 92, 92, 1),
        (100, 106, 99, 105, 0),
    ])
    costs = _costs()
    costs["brokerage_rate"] = 0.01
    trades, curve = run_backtest(_spec(), bars, costs, initial_capital=1000)

    assert trades["status"].tolist() == ["closed", "closed", "open"]
    assert pd.isna(trades.iloc[-1]["exit_time"])
    assert trades.iloc[-1]["unrealised_pnl"] == pytest.approx(8)

    with patch.object(Path, "write_text") as write:
        write_metrics(compute_metrics(trades, curve))
    report = json.loads(write.call_args.args[0])
    assert report["open_trades"] == [{"entry_time": bars.index[-1].isoformat(), "unrealised_pnl": 8}]
    assert report["n_trades"]["value"] == 2
    assert report["win_rate"]["value"] == 0.5
    assert report["expectancy"]["value"] == pytest.approx(-4)
    assert report["profit_factor"]["value"] == pytest.approx(11.84 / 19.84)


def test_sample_gate_wraps_every_metric_at_29_trades():
    trades = pd.DataFrame({
        "net_pnl": [2, -1] * 14 + [2],
        "gross_pnl": [2, -1] * 14 + [2],
        "cost_items": [{"total": 0}] * 29,
        "r_multiple": [2, -1] * 14 + [2],
    })
    curve = pd.DataFrame(
        {"equity": [100, 98, 99], "exposed": [False, True, True]},
        index=pd.date_range("2024-01-01", periods=3, freq="D"),
    )
    metrics = compute_metrics(trades, curve)

    assert metrics["n_trades"] == {"value": 29, "status": "INCONCLUSIVE"}
    assert metrics["open_trades"] == []
    assert all(item["status"] == "INCONCLUSIVE" and "value" in item
               for name, item in metrics.items() if name != "open_trades")
    assert metrics["net_pnl"]["value"] == 16
    assert metrics["max_drawdown_depth"]["value"] == 2
    assert metrics["max_drawdown_duration_bars"]["value"] == 2
    assert sample_gate({"n_trades": 30}) == {"n_trades": 30}
    with patch.object(Path, "write_text") as write:
        write_metrics(metrics)
    assert list(json.loads(write.call_args.args[0])) == sorted(metrics)
