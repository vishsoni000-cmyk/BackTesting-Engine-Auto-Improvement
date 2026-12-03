import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest


@pytest.fixture
def run_workspace():
    path = Path(__file__).resolve().parents[1] / f".p5-test-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)


def test_sma_crossover_run(run_workspace):
    root = Path(__file__).resolve().parents[2]
    trials_path = run_workspace / "trials.json"
    env = dict(os.environ, PYTHONPATH=str(root), AUTOBACKTEST_TRIALS_PATH=str(trials_path))

    def cli(*args, check=True):
        result = subprocess.run(
            [sys.executable, "-m", "autobacktest", *map(str, args)],
            cwd=run_workspace, env=env, text=True, capture_output=True,
        )
        if check:
            assert result.returncode == 0, result.stderr
        return result

    data_path = run_workspace / "synthetic_TESTONLY.csv"
    prices = [100, 101, 102, 103, 102, 101] * 180
    pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=len(prices), freq="min"),
        "open": prices, "high": prices, "low": prices, "close": prices, "volume": 1,
    }).to_csv(data_path, index=False)

    spec = {
        "instrument": "SYNTHETIC",
        "market": "spot",
        "timeframe": "1m",
        "data_range": {"start": "2024-01-01", "end": "2024-01-02"},
        "entry": {"mode": "all", "conditions": [{
            "left": {"ind": "sma", "n": 2},
            "op": "cross_above",
            "right": {"ind": "sma", "n": 4},
        }]},
        "exit": {"sl": None, "tp": None, "trailing": None, "time_stop": 2},
        "sizing": {"fixed_qty": 1},
        "session_filter": None,
        "max_positions": 1,
    }
    spec["sources"] = dict.fromkeys((
        "instrument", "timeframe", "data_range", "data_range.start", "data_range.end",
        "entry", "entry.mode", "entry.conditions", "entry.conditions[0]", "entry.conditions[0].left",
        "entry.conditions[0].left.ind", "entry.conditions[0].left.n", "entry.conditions[0].op",
        "entry.conditions[0].right", "entry.conditions[0].right.ind", "entry.conditions[0].right.n",
        "exit", "exit.sl", "exit.tp", "exit.trailing", "exit.time_stop", "sizing", "sizing.fixed_qty",
        "session_filter", "max_positions",
    ), "user_stated")
    spec_path = run_workspace / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    missing = cli("run", spec_path, data_path, check=False)
    assert missing.returncode != 0 and "--capital" in missing.stderr
    assert not (run_workspace / "runs").exists()

    run_id = cli("run", spec_path, data_path, "--capital", 25_000, "--periods-per-year", 252,
                 "--allow-zero-costs").stdout.strip()
    run_dir = run_workspace / "runs" / run_id
    assumptions = {entry["field"]: entry for entry in json.loads((run_dir / "assumptions.json").read_text())}
    assert assumptions["initial_capital"] == {"field": "initial_capital", "value": 25_000, "source": "user_stated"}
    for field in ("validator.max_dd_worsen_pct", "splits.ratios", "splits.purge_bars",
                  "metrics.bootstrap_seed", "slippage_value"):
        assert assumptions[field]["source"] == "default_assumed"

    cli("critic-pack", run_id)
    pack = (run_dir / "critic_input.md").read_text(encoding="utf-8")
    assert pack.endswith((root / "autobacktest" / "prompts" / "critic.md").read_text(encoding="utf-8"))
    for block in pack.split("```json\n")[1:]:
        assert set(json.loads(block.split("```", 1)[0])) == {"train", "validation"}
    packed_trades = pack.split("```csv\n", 1)[1].split("```", 1)[0]
    assert {row["split"] for row in csv.DictReader(io.StringIO(packed_trades))} == {"train", "validation"}
    with (run_dir / "trades.csv").open(newline="") as trades:
        held_out = [row["entry_time"] for row in csv.DictReader(trades) if row["split"] == "test"]
    assert held_out and all(timestamp not in pack for timestamp in held_out)

    hypothesis_path = run_workspace / "hypothesis.json"
    for k, diff in enumerate(({"exit.time_stop": 2}, {"sizing.fixed_qty": 1}), start=1):
        hypothesis_path.write_text(json.dumps({"diff": diff}), encoding="utf-8")
        cli("validate", run_id, hypothesis_path)
        comparison = json.loads((run_dir / "comparison.json").read_text())
        assert comparison["k"] == k and comparison["verdict"] == "REJECT"
        assert json.loads(trials_path.read_text()) == {comparison["data_hash"]: k}

    report_result = cli("report", run_id, check=False)
    assert report_result.returncode == 0, report_result.stderr
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert report.splitlines()[:3] == [
        "COSTS ARE ZERO: net equals gross", "", "No tested change improved out-of-sample results.",
    ]
    sections = ("Assumptions Ledger", "Data Quality", "Metrics", "Robustness", "Hypothesis 1", "Hypothesis 2")
    assert [report.index(section) for section in sections] == sorted(report.index(section) for section in sections)
    assert "CI lower | CI upper | sample_gate" in report
    assert report.count("Metric | Baseline | Candidate") == 6
    assert report.count("Verdict **REJECT**") == 2

    assumptions["initial_capital"]["source"] = "probably"
    (run_dir / "assumptions.json").write_text(json.dumps(list(assumptions.values())), encoding="utf-8")
    failure = cli("report", run_id, check=False)
    assert failure.returncode != 0 and "claim_check failed" in failure.stderr
