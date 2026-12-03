import json
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import pandas as pd
import pytest

try:
    from autobacktest import claim_check, validator
    from autobacktest.spec import StrategySpec
except ModuleNotFoundError as exc:
    if exc.name != "autobacktest":
        raise
    import claim_check
    import validator
    from spec import StrategySpec


@pytest.fixture
def work_dir():
    parent = Path(__file__).resolve().parents[1]
    directory = parent / f".p4-test-{uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        if directory.resolve().parent == parent:
            rmtree(directory)


@pytest.fixture
def scenario(work_dir, monkeypatch):
    values = {
        "instrument": "TEST",
        "market": "spot",
        "timeframe": "1d",
        "data_range": {"start": "2025-01-01", "end": "2025-12-31"},
        "entry": {"mode": "all", "conditions": [{"left": {"col": "volume"}, "op": ">", "right": 0}]},
        "exit": {"sl": 2, "tp": 1, "trailing": None, "time_stop": 1},
        "sizing": {"fixed_qty": 10},
        "session_filter": None,
        "max_positions": 1,
    }
    values["sources"] = dict.fromkeys(values, "user_stated")
    hypothesis = {
        "id": "higher-target",
        "diff": {"exit.tp": 2},
        "predicted_metric": "expectancy",
        "predicted_direction": "increase",
        "falsifier": "Test expectancy does not increase.",
    }
    costs = dict.fromkeys(
        (
            "brokerage_rate",
            "exchange_charges_rate",
            "transaction_tax_buy_rate",
            "transaction_tax_sell_rate",
            "gst_rate",
            "stamp_duty_buy_rate",
            "stamp_duty_sell_rate",
            "slippage_value",
            "max_gap_share",
            "max_dd_worsen_pct",
        ),
        0.0,
    )
    costs.update(slippage_mode="pct", initial_capital=100_000)
    with monkeypatch.context() as patch:
        patch.chdir(work_dir)
        patch.setenv("AUTOBACKTEST_TRIALS_PATH", str(work_dir / "trials.json"))
        yield StrategySpec.from_dict(values), hypothesis, costs


def _bars(n, train_only=False):
    data = pd.DataFrame(
        {"open": 100.0, "high": 103.0, "low": 100.0, "close": 100.0, "volume": 1000},
        index=pd.date_range("2025-01-01", periods=n),
    )
    data.attrs["purge_bars"] = 0
    if train_only:
        data.loc[data.index[n // 10 :], "high"] = 100.0
    return data


def test_accept_clear_improvement(scenario, work_dir):
    spec, hypothesis, costs = scenario
    data = _bars(180)
    result = validator.validate(spec, hypothesis, data, costs, "accept")

    assert result["verdict"] == "ACCEPT"
    assert result["k"] == 1
    assert result["assumptions_ledger"]["validator.confidence"] == pytest.approx(0.95)
    assert result["pooled_oos"]["trades"] >= 100
    test = result["splits"]["test"]
    assert test["candidate"]["closed_trades"] >= 30
    assert test["candidate"]["expectancy"] > test["baseline"]["expectancy"]
    assert result["pooled_oos"]["diff_ci_95"]["lower"] > 0
    assert spec.sizing["fixed_qty"] == 10
    assert spec.exit["tp"] == 1
    assert "run_id" not in data.attrs
    assert json.loads((work_dir / "runs/accept/validation.json").read_text()) == result


def test_reject_train_only_improvement(scenario):
    spec, hypothesis, costs = scenario
    result = validator.validate(spec, hypothesis, _bars(320, train_only=True), costs, "train")
    train = result["splits"]["train"]
    test = result["splits"]["test"]

    assert len(train) == 4
    assert all(fold["candidate"]["expectancy"] > fold["baseline"]["expectancy"] for fold in train)
    assert test["candidate"]["closed_trades"] >= 30
    assert test["candidate"]["expectancy"] == test["baseline"]["expectancy"]
    assert result["verdict"] == "REJECT"
    assert result["pooled_oos"]["trades"] >= 100
    assert result["pooled_oos"]["diff_ci_95"]["lower"] == 0


def test_inconclusive_at_29_test_trades(scenario):
    spec, hypothesis, costs = scenario
    data = _bars(180)
    test_start = 4 * len(data) // 5
    data.loc[data.index[test_start:test_start + 6], "volume"] = 0
    result = validator.validate(spec, hypothesis, data, costs, "short")

    assert result["splits"]["test"]["candidate"]["closed_trades"] == 29
    assert result["pooled_oos"]["trades"] >= 100
    assert result["pooled_oos"]["diff_ci_95"]["lower"] > 0
    assert result["assumptions_ledger"]["validator.min_test_trades"] == 30
    assert result["verdict"] == "INCONCLUSIVE"

    data.loc[data.index[test_start + 5], "volume"] = 1000
    qualified = validator.validate(spec, hypothesis, data, costs, "at-floor")
    assert qualified["splits"]["test"]["candidate"]["closed_trades"] == 30
    assert qualified["verdict"] == "ACCEPT"


def test_k_persists_across_calls(scenario, work_dir):
    spec, hypothesis, costs = scenario
    data = _bars(155)
    path = work_dir / "runs/repeated/hypotheses_log.json"
    trials_path = work_dir / "trials.json"
    first = validator.validate(spec, hypothesis, data, costs, "repeated")
    original = json.loads(path.read_text())
    assert original == [{"k": 1, "hypothesis": hypothesis}]
    assert json.loads(trials_path.read_text()) == {first["data_hash"]: 1}
    second = validator.validate(spec, hypothesis, data, costs, "repeated")

    assert (first["k"], second["k"]) == (1, 2)
    assert second["assumptions_ledger"]["validator.confidence"] == pytest.approx(0.95)
    assert second["data_hash"] == first["data_hash"]
    assert json.loads(trials_path.read_text()) == {second["data_hash"]: 2}
    assert json.loads(path.read_text()) == original + [{"k": 2, "hypothesis": hypothesis}]


def test_unknown_path_rejected_and_logged(scenario, work_dir):
    spec, hypothesis, costs = scenario
    hypothesis["diff"] = {"sizing.missing": 20}
    data = _bars(155)
    with pytest.raises(ValueError, match=r"^Unknown diff path: 'sizing\.missing'$"):
        validator.validate(spec, hypothesis, data, costs, "invalid")

    path = work_dir / "runs/invalid/hypotheses_log.json"
    assert json.loads(path.read_text()) == [{"k": 1, "hypothesis": hypothesis}]
    digest = sha256(data.to_csv(lineterminator="\n").encode("utf-8")).hexdigest()
    assert json.loads((work_dir / "trials.json").read_text()) == {digest: 1}
    assert spec.sizing["fixed_qty"] == 10


def test_claim_check_flags_invented_number_and_forbidden_word(work_dir):
    evidence = work_dir / "metrics.json"
    evidence.write_text(json.dumps({"test": [{"net_pnl": 1200}, {"expectancy": 2.5}]}))

    result = claim_check.check("Net PnL was 1,204. Expectancy likely reached 99.", [evidence])
    assert result["status"] == "fail"
    assert result["unmatched_numbers"] == [99]
    assert any("likely" in reason for reason in result["reasons"])
    assert claim_check.check("Expectancy was 2.51.", [evidence])["status"] == "ok"
