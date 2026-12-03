import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import pandas as pd
import pytest

from costs import _read_config
from robustness import monte_carlo, run_robustness
from spec import StrategySpec
from splits import get_split


@pytest.fixture
def p3_directory(monkeypatch):
    path = Path(__file__).resolve().parents[1] / f".p3-test-{uuid4().hex}"
    path.mkdir()
    try:
        with monkeypatch.context() as context:
            context.chdir(path)
            yield path
    finally:
        rmtree(path)


def test_split_ordering_and_purge_gap(p3_directory):
    index = pd.date_range("2024-01-01", periods=30)
    bars = pd.DataFrame(index=index[::-1])
    bars.attrs.update(purge_bars=5, run_id="ordered")

    assert get_split(bars, "train").index.equals(index[:12])
    assert get_split(bars, "validation").index.equals(index[17:21])
    assert get_split(bars, "test").index.equals(index[26:])


def test_splits_do_not_overlap_with_default_gap(p3_directory):
    bars = pd.DataFrame(index=pd.date_range("2024-01-01", periods=140))
    bars.attrs["run_id"] = "default-gap"

    train, validation, test = (get_split(bars, name).index for name in ("train", "validation", "test"))

    assert (len(train), len(validation), len(test)) == (60, 20, 20)
    assert (validation[0] - train[-1]).days == 21
    assert (test[0] - validation[-1]).days == 21
    assert train.intersection(validation).empty
    assert train.intersection(test).empty
    assert validation.intersection(test).empty
    assert bars.attrs["assumptions_ledger"].entries["splits.purge_bars"] == 20


def test_seeded_monte_carlo_is_reproducible_and_uses_closed_trades():
    trades = pd.DataFrame({"status": ["closed"] * 4 + ["open"], "net_pnl": [7, -5, 6, -4, -100]})

    results = monte_carlo(trades, seed=31)

    assert results == monte_carlo(trades, seed=31)
    assert results == monte_carlo(trades.iloc[:4], seed=31)
    drawdown = results["max_drawdown"]
    assert drawdown["p5"] == 5
    assert 5 <= drawdown["p50"] <= 9
    assert drawdown["p95"] == 9
    assert results["final_pnl"] == {"p5": 4, "p50": 4, "p95": 4}


def test_synthetic_strategy_flags_fragile_and_writes_report(p3_directory):
    values = {
        "instrument": "synthetic",
        "market": "spot",
        "timeframe": "1d",
        "data_range": {"start": "2024-01-01", "end": "2024-01-03"},
        "entry": {"mode": "all", "conditions": [{"left": {"col": "close"}, "op": ">", "right": 10.5}]},
        "exit": {"sl": 1, "tp": 1, "trailing": None, "time_stop": None},
        "sizing": {"fixed_qty": 1},
        "max_positions": 1,
        "session_filter": None,
    }
    values["sources"] = dict.fromkeys(values, "user_stated")
    spec = StrategySpec.from_dict(values)
    bars = pd.DataFrame(
        {"open": [10, 10, 11], "high": [11, 11, 12], "low": [10, 10, 11], "close": [10, 11, 12]},
        index=pd.date_range("2024-01-01", periods=3),
    )
    cost_config = dict(_read_config(), slippage_mode="pct", slippage_value=0.01)
    path = p3_directory / "robustness.json"

    results = run_robustness(spec, bars, cost_config, initial_capital=100)

    threshold = results["sensitivity"]["entry.conditions[0].right"]
    assert threshold["flag"] == "FRAGILE"
    assert threshold["levels"]["0%"]["net_pnl"] > 0
    assert threshold["levels"]["+20%"]["net_pnl"] == 0
    assert threshold["levels"]["+20%"]["expectancy"] is None
    assert results["cost_stress"]["net_pnl"] == pytest.approx(-0.23)
    assert cost_config["slippage_value"] == 0.01
    assert json.loads(path.read_text(encoding="utf-8")) == results


def test_test_access_counter_increments_per_run(p3_directory):
    bars = pd.DataFrame(index=pd.date_range("2024-01-01", periods=10))
    bars.attrs.update(purge_bars=0, run_id="first")
    path = Path("runs/first/test_access.json")

    get_split(bars, "train")
    get_split(bars, "validation")
    assert not path.exists()
    get_split(bars, "test")
    assert json.loads(path.read_text(encoding="utf-8")) == {"count": 1}
    get_split(bars.copy(), "test")
    assert json.loads(path.read_text(encoding="utf-8")) == {"count": 2}

    with ThreadPoolExecutor(max_workers=2) as workers:
        accesses = [workers.submit(get_split, bars.copy(), "test") for _ in range(2)]
        for access in accesses:
            access.result()
    assert json.loads(path.read_text(encoding="utf-8")) == {"count": 4}

    bars.attrs["run_id"] = "second"
    get_split(bars, "test")
    assert json.loads(Path("runs/second/test_access.json").read_text(encoding="utf-8")) == {"count": 1}
