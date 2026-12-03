import hashlib
import json
import sys
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autobacktest import validator
from autobacktest.costs import _read_config


_FLIP = {"entry.side": "long"}
_SOURCE = "user_stated"


@pytest.fixture
def validation_session(monkeypatch):
    root = Path(__file__).resolve().parents[1] / f".p08-test-{uuid4().hex}"
    root.mkdir()
    try:
        with monkeypatch.context() as session:
            session.chdir(root)
            session.setenv("AUTOBACKTEST_TRIALS_PATH", str(root / "trials.json"))
            yield root
    finally:
        rmtree(root)


def _spec(*, planted=False):
    values = {
        "instrument": "SYNTHETIC",
        "timeframe": "1d",
        "data_range": {"start": "2020-01-01", "end": "2022-01-01"},
        "entry": {"conditions": [{"left": {"col": "volume"}, "op": ">", "right": 0}],
                  "mode": "all", "side": "short"},
        "exit": {"sl": 2 if planted else 10, "tp": 2 if planted else None,
                 "trailing": None, "time_stop": 1},
        "sizing": {"fixed_qty": 1},
        "session_filter": None,
        "max_positions": 1,
        "market": "spot",
    }
    values["sources"] = dict.fromkeys(values, _SOURCE)
    return values


def _bars(seed=None):
    count = 180
    if seed is None:
        opening = np.full(count, 100.0)
        high, low = opening + 2.5, opening - 0.1
    else:
        opening = 100 + np.random.default_rng(seed).choice([-0.5, 0.5], count).cumsum()
        high, low = opening + 0.1, opening - 0.1
    return pd.DataFrame(
        {"open": opening, "high": high, "low": low, "close": opening, "volume": 1},
        index=pd.date_range("2020-01-01", periods=count, name="timestamp"),
    )


def _validate(root, bars, diff, *, planted=False):
    data_path = root / "input.csv"
    bars.to_csv(data_path)
    config = {**_read_config(), "initial_capital": 10_000, "periods_per_year": 365}
    return validator.validate(_spec(planted=planted), diff, bars, config, "p08", data_path=data_path)


def test_identical_candidate_is_rejected(validation_session):
    result = _validate(validation_session, _bars(), {})
    oos = result["pooled_oos"]
    assert oos["trades"] >= 100
    assert oos["diff_mean_net_r"] == 0
    assert oos["diff_ci_95"] == {"lower": 0, "upper": 0}
    assert result["verdict"] == "REJECT"


def test_random_walk_acceptance_rate_below_five_percent():
    baseline = validator.StrategySpec.from_dict(_spec())
    candidate = validator._apply_diff(baseline, _FLIP)
    config = _read_config()
    capital = 10_000
    accepted = 0
    for seed in range(200):
        bars = _bars(seed)
        oos = [validator._run_slice(spec, bars.iloc[28:143], config, capital)
               for spec in (baseline, candidate)]
        test = [validator._run_slice(spec, bars.iloc[144:], config, capital)
                for spec in (baseline, candidate)]
        paired = validator._paired_diff(oos[0][1], oos[1][1])
        assert len(paired) >= 100
        drawdown = [result[0]["max_drawdown"] for result in oos]
        verdict, _ = validator._verdict(
            paired, validator._bootstrap_ci(paired), drawdown, test, 0.10, 1
        )
        accepted += verdict == "ACCEPT"
    assert accepted / 200 < 0.05


def test_planted_edge_is_accepted(validation_session):
    result = _validate(validation_session, _bars(), _FLIP, planted=True)
    assert result["verdict"] == "ACCEPT"
    assert result["pooled_oos"]["diff_ci_95"]["lower"] > 0
    assert result["pooled_oos"]["deflated_sharpe_probability"] >= 0.95


def test_critic_omits_holdout_and_batch_runs_it_once(validation_session, monkeypatch):
    original = validator.run_backtest
    bars = _bars()
    holdout = []

    def capture(spec, frame, config, *, initial_capital):
        if frame.index[0] >= bars.index[144]:
            holdout.append(spec.entry["side"])
        return original(spec, frame, config, initial_capital=initial_capital)

    monkeypatch.setattr(validator, "run_backtest", capture)
    result = _validate(validation_session, bars, [_FLIP, {}, _FLIP], planted=True)
    output = validation_session / "runs" / "p08"
    internal = json.loads((output / "validation.json").read_text(encoding="utf-8"))
    critic = json.loads((output / "validation_critic.json").read_text(encoding="utf-8"))
    assert internal == result
    assert holdout == ["short", "long"]
    for private, visible in zip(internal["hypotheses"], critic["hypotheses"], strict=True):
        assert set(visible["splits"]) == {"train", "validation"}
        assert set(visible) == {"splits"}
        splits = private["splits"]
        assert len(splits["train"]) == len(splits["validation"]) == 4
        for train, validation in zip(splits["train"], splits["validation"], strict=True):
            assert train["start_bar"] == 0
            assert validation["start_bar"] - train["end_bar_exclusive"] == 1
        assert splits["test"]["start_bar"] == 144
        assert splits["test"]["start_bar"] - splits["validation"][-1]["end_bar_exclusive"] == 1


def test_trial_counter_persists_across_calls(validation_session):
    bars = _bars()
    first = _validate(validation_session, bars, {})
    second = _validate(validation_session, bars, _FLIP)
    digest = hashlib.sha256((validation_session / "input.csv").read_bytes()).hexdigest()
    assert first["data_hash"] == second["data_hash"] == digest
    assert first["spec_hash"] != second["spec_hash"]
    assert first["config_hash"] == second["config_hash"]
    assert (first["k"], second["k"]) == (1, 2)
    assert json.loads((validation_session / "trials.json").read_text(encoding="utf-8")) == {digest: 2}
