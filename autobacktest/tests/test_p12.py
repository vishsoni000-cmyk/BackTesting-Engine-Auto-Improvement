import json

import pandas as pd
import pytest

from test_p08 import _bars, _spec, validation_session

from autobacktest import cli, validator


@pytest.fixture
def run_dir(validation_session, capsys):
    spec = _spec()
    spec["exit"]["tp"] = {"unit": "r_multiple", "value": 3}
    cli._write_json(validation_session / "spec.json", spec)
    _bars().to_csv(validation_session / "bars.csv")
    cli.main(["run", "spec.json", "bars.csv", "--capital", "10000", "--periods-per-year", "365",
              "--allow-zero-costs"])
    run_dir = validation_session / "runs" / capsys.readouterr().out.strip()
    trade_path = run_dir / "trades.csv"
    trades = pd.read_csv(trade_path, keep_default_na=False, na_values={"gross_pnl": [""], "net_pnl": [""]})
    pooled = trades["split"].isin(cli._CRITIC_SPLITS) & trades["status"].eq("closed")
    trades["total_costs"] = 0.0
    trades.loc[pooled, "exit_reason"] = "time"
    trades.loc[pooled, ["gross_pnl", "net_pnl", "total_costs"]] = [0, -1, 1]
    trades.loc[~pooled, "exit_reason"] = "tp"
    trades.loc[~pooled, "net_pnl"] = 10000
    trades.to_csv(trade_path, index=False)
    return run_dir


def _source(run_dir, diffs):
    path = run_dir / "critic.json"
    cli._write_json(path, {"hypotheses": [
        {"id": rule, "mechanism": "External mechanism", "diff": diff,
         "predicted": {"metric": "expectancy", "direction": "up"}, "falsifier": "External falsifier"}
        for rule, diff in diffs
    ]})
    return path


def test_default_negative_edge_consumes_no_trial(run_dir, validation_session):
    cli.main(["improve", run_dir.name])
    result = cli._read_json(run_dir / "improvement.json")
    assert result == {
        "baseline_run": run_dir.name, "mode": "default", "hypotheses": [],
        "headline": "No demonstrable edge in train+validation: no tweaks proposed.",
        "summary_text": "No demonstrable edge in train+validation: no tweaks proposed.",
        "strategy_after_text": "Keep the original strategy. No tested change passed all gates.",
    }
    assert not (validation_session / "trials.json").exists()
    assert result["headline"] in (run_dir / "improvement.md").read_text(encoding="utf-8")
    assert result["headline"] in (run_dir / "report.html").read_text(encoding="utf-8")


def test_explore_filters_rules_and_counts_trials(run_dir, validation_session):
    cli.main(["improve", run_dir.name, "--explore"])
    result = cli._read_json(run_dir / "improvement.json")
    assert result["mode"] == "explore"
    first, = result["hypotheses"]
    assert (first["id"], first["observed"], first["diff"], first["k"]) == (
        "R2", {"tp_exit_share": 0.0}, {"exit.tp.value": 1.5}, 1,
    )
    assert first["splits"]["test"] is not None
    assert len(first["gates"]) == 6
    assert first["deltas"]["test"]["n_trades"] == (
        first["splits"]["test"]["candidate"]["n_trades"] - first["splits"]["test"]["baseline"]["n_trades"]
    )
    assert "R2" in (run_dir / "report.html").read_text(encoding="utf-8")

    spec_path = run_dir / "spec.json"
    spec = cli._read_json(spec_path)
    spec["exit"]["sl"] = {"unit": "price", "value": 10}
    cli._write_json(spec_path, spec)
    cli.main(["improve", run_dir.name, "--explore"])
    result = cli._read_json(run_dir / "improvement.json")
    assert [(item["id"], item["k"]) for item in result["hypotheses"]] == [("R1", 2), ("R2", 3)]
    assert list(cli._read_json(validation_session / "trials.json").values()) == [3]
    assert result["hypotheses"][0]["diff"] == {"exit.sl.value": 15}


def test_trailing_rule_uses_closed_trade_mean():
    spec = {"exit": {"trailing": {"value": 1}}}
    closed = pd.DataFrame({"exit_reason": ["trail", "time"], "net_pnl": [-3, 1],
                           "costs": [0, 0], "gross_pnl": [-3, 1]})
    item, = cli._explore(spec, closed)
    assert (item["id"], item["observed"], item["diff"]) == (
        "R3", {"trail_mean_net_pnl": -3}, {"exit.trailing": None},
    )
    assert list(cli._explore(spec, closed.assign(net_pnl=[1, -3]))) == []


@pytest.mark.parametrize("diff", [{"exit.unknown": 1}, {"diff": {"exit.tp.value": 2}}])
def test_external_unknown_path_is_logged_and_counted(run_dir, validation_session, diff):
    with pytest.raises(ValueError, match="^Unknown diff path$"):
        cli._improve(run_dir, source=_source(run_dir, [("unknown", diff)]))
    assert list(cli._read_json(validation_session / "trials.json").values()) == [1]
    assert cli._read_json(run_dir / "hypotheses_log.json") == [{"k": 1, "hypothesis": diff}]


@pytest.mark.parametrize(("verdicts", "headline"), [
    (["REJECT", "REJECT"], "No tested change improved out-of-sample results."),
    (["ACCEPT", "ACCEPT"], "ACCEPTED: first, second"),
    (["REJECT", "INCONCLUSIVE"], "INCONCLUSIVE: insufficient out-of-sample evidence."),
])
def test_headlines_and_schema_without_test_access(run_dir, monkeypatch, verdicts, headline):
    baseline = {"closed_trades": 2, "net_pnl": 8, "expectancy": 4, "max_drawdown": 3}
    comparison = {"baseline": baseline, "candidate": {**baseline, "net_pnl": 10, "expectancy": 5}}
    calls = []

    def validate(spec, diff, bars, config, run_id):
        calls.append(diff)
        assert config == cli._read_json(run_dir / "run_config.json")
        assert spec == cli._read_json(run_dir / "spec.json")
        assert bars.index.name == "timestamp" and run_id == run_dir.name
        return {"k": len(calls), "verdict": verdicts[len(calls) - 1],
                "splits": {"train": [comparison], "validation": [comparison]}}

    monkeypatch.setattr(validator, "validate", validate)
    diffs = [{"exit.tp.value": 2}, {"exit.tp.value": 4}]
    source = _source(run_dir, list(zip(("first", "second"), diffs)))
    cli.main(["improve", run_dir.name, "--from", str(source), "--max", "2"])
    result = json.loads((run_dir / "improvement.json").read_text(encoding="utf-8"))
    assert calls == diffs
    assert set(result) == {"baseline_run", "mode", "headline", "hypotheses", "summary_text", "strategy_after_text"}
    assert result["headline"] == headline
    assert result["mode"] == "from"
    for k, item in enumerate(result["hypotheses"], 1):
        assert set(item) == {"id", "observed", "mechanism", "diff", "predicted", "falsifier", "k", "verdict", "splits",
                             "change_text", "unchanged_text", "why_text", "deltas", "paired_diff", "gates", "verdict_text"}
        assert item["k"] == k and item["observed"] == {}
        assert set(item["splits"]) == {"train", "validation", "test"}
        assert item["splits"]["test"] is None
        for split in cli._CRITIC_SPLITS:
            assert item["splits"][split] == {
                "baseline": {"n_trades": 2, "net_pnl": 8, "expectancy": 4, "max_drawdown_depth": 3},
                "candidate": {"n_trades": 2, "net_pnl": 10, "expectancy": 5, "max_drawdown_depth": 3},
            }
