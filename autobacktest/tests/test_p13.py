import re

import pandas as pd
import pytest

from autobacktest import cli, validator
from autobacktest.spec import StrategySpec
from test_p12 import _source, run_dir, validation_session


@pytest.fixture
def baseline(run_dir):
    path = run_dir / "spec.json"
    spec = cli._read_json(path)
    spec["entry"] = {"mode": "all", "conditions": [
        {"left": {"ind": "ema", "n": 9}, "op": "cross_above", "right": {"ind": "vwap"}},
    ]}
    spec["exit"]["tp"]["value"] = 2
    spec["sources"] = {"entry" if key.startswith("entry") else key: source
                       for key, source in spec["sources"].items()}
    spec["sources"]["entry"] = "user_stated"
    StrategySpec.from_dict(spec)
    cli._write_json(path, spec)
    return spec


def test_improvement_report(run_dir, baseline, monkeypatch):
    previous = {"closed_trades": 30, "net_pnl": 50, "expectancy": 1.234567891234567,
                "win_rate": 0.5, "profit_factor": 1.234567891234567, "max_drawdown": 3}
    candidate = {**previous, "closed_trades": 31, "net_pnl": 60, "expectancy": 2,
                 "win_rate": 0.6, "profit_factor": 2, "max_drawdown": 2}
    comparison = {"baseline": previous, "candidate": candidate}
    gates = [{"name": "CI", "passed": False, "detail": "Below zero."},
             {"name": "Trades", "passed": True, "detail": "Minimum met."},
             {"name": "Drawdown", "passed": False, "detail": "Limit exceeded."}]
    verdict = "REJECT"

    def validate(*args):
        return {"k": 1, "verdict": verdict, "splits": {"train": [comparison], "validation": [comparison]},
                "pooled_oos": {"trades": 30, "diff_mean_net_r": 0.123456789123456,
                               "diff_ci_95": {"lower": -0.02, "upper": 0.3}},
                "gates": gates}

    monkeypatch.setattr(validator, "validate", validate)
    source = _source(run_dir, [("target", {"exit.tp.value": 1.5})])
    cli._improve(run_dir, source=source)
    result = cli._read_json(run_dir / "improvement.json")
    item, = result["hypotheses"]
    assert item["change_text"] == "CHANGED: Take-profit target (multiple of risk, R) from 2 to 1.5."
    assert "Take-profit" not in item["unchanged_text"]
    assert "Entry: long when EMA(9) crosses above VWAP" in item["unchanged_text"]
    assert item["verdict_text"] == "REJECTED because: CI (Below zero.), Drawdown (Limit exceeded.)"
    assert item["paired_diff"] == {"mean": 0.123456789123456, "ci_low": -0.02, "ci_high": 0.3, "n": 30}
    assert set(item["deltas"]) == {"train", "validation"}
    assert item["deltas"]["validation"] == pytest.approx({
        "n_trades": 1, "net_pnl": 10, "expectancy": 2 - previous["expectancy"], "win_rate": 0.1,
        "profit_factor": 2 - previous["profit_factor"], "max_drawdown_depth": -1,
    })
    assert result["strategy_after_text"] == "Keep the original strategy. No tested change passed all gates."
    improved = run_dir / "spec_improved.json"
    assert not improved.exists()

    html = (run_dir / "report.html").read_text(encoding="utf-8")
    panel = html.split('<section id="improvements"', 1)[1].split("</section>", 1)[0]
    assert "{" not in panel and not re.search(r"\.\d{15,}", html)
    assert '<span class="positive">-1.00</span>' in panel
    assert "0.123 R" in panel and "10.0%" in panel and "Limit exceeded." in panel

    verdict = "ACCEPT"
    gates = [{**gate, "passed": True} for gate in gates]
    cli._improve(run_dir, source=source)
    result = cli._read_json(run_dir / "improvement.json")
    assert result["hypotheses"][0]["verdict_text"] == "ACCEPTED: all gates passed."
    assert result["strategy_after_text"].endswith(item["change_text"])
    spec = StrategySpec.from_dict(cli._read_json(improved))
    assert spec.exit["tp"]["value"] == 1.5 and spec.sources["exit.tp.value"] == "default_assumed"
    assert {"field": "improvement.applied", "value": item["change_text"], "source": "default_assumed"} in (
        cli._read_json(run_dir / "assumptions.json")
    )
    cli.main(["report", run_dir.name])
    verdict = "REJECT"
    cli._improve(run_dir, source=source)
    assert not improved.exists()


def test_explore_indicator_lengths_and_time_stop(baseline):
    bar_index = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC").delete(3)
    closed = pd.DataFrame({"exit_reason": ["tp", "tp", "sl"], "net_pnl": [3, 2, -1],
                           "costs": [0, 0, 0], "gross_pnl": [3, 2, -1],
                           "entered": bar_index[[1, 2, 0]], "exited": bar_index[[3, 5, 10]]})
    baseline["exit"]["time_stop"] = None
    r5, low, high = cli._explore(baseline, closed, bar_index=bar_index)
    path = "entry.conditions[0].left.n"
    assert [r5["id"], low["id"], high["id"]] == ["R5", "R4", "R4"]
    assert r5["observed"] == {"median_hold_bars_winners": 2.5}
    assert r5["diff"] == {"exit.time_stop": 8}
    assert not cli._candidate_fits_bars(r5, bar_index)
    assert low["observed"] == high["observed"] == {"parameter": path, "value": 9}
    assert [low["diff"], high["diff"]] == [{path: 7}, {path: 11}]
