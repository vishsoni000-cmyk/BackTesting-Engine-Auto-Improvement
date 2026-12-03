import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import pytest


@pytest.fixture
def synthetic_run():
    root = Path(__file__).resolve().parents[2]
    workspace = root / "autobacktest" / f".p11-test-{uuid4().hex}"
    workspace.mkdir()
    try:
        run = workspace / "runs" / "synthetic"
        run.mkdir(parents=True)
        start = datetime(2024, 1, 4, 10, tzinfo=timezone.utc)
        rows = []
        for index in range(40):
            entry = start + timedelta(days=2 * index, hours=index % 6)
            net = 3 * (index % 7 - 2)
            rows.append({
                "entry_time": entry.isoformat(),
                "exit_time": (entry + timedelta(hours=index % 9 + 1)).isoformat(),
                "side": "short" if index % 2 else "long",
                "entry_price": 100,
                "exit_price": 100 + net,
                "exit_reason": "stop" if net < 0 else "target",
                "qty": 2,
                "gross_pnl": net,
                "cost_items": {"total": 0},
                "net_pnl": net,
                "risk_per_unit": 3 + index % 2,
                "status": "closed",
                "split": "train" if index < 25 else "validation",
            })
        rows.append({**rows[0], "entry_time": "2024-04-17T13:37:00+00:00",
                     "exit_time": "", "status": "open", "net_pnl": 99999})
        rows.append({**rows[0], "entry_time": "2024-05-23T13:37:00+00:00",
                     "exit_time": "2024-05-23T14:37:00+00:00", "split": "test", "net_pnl": 98765})
        rows.append({**rows[-1], "entry_time": "2024-05-27T13:37:00+00:00",
                     "exit_time": "", "status": "open"})
        with (run / "trades.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        splits = ("train", "validation", "test")
        metrics = {
            "funding_modelled": False,
            "train": {"sharpe": 1.25, "sortino": {"value": 2.5, "status": "INCONCLUSIVE"}},
            "validation": {"sharpe": -0.75, "sortino": None},
            "test": {"net_pnl": 98765},
        }
        artifacts = {
            "assumptions": [
                {"field": "costs.warning", "value": "COSTS ARE ZERO: net equals gross", "source": "default_assumed"},
                {"field": "initial_capital", "value": 1000, "source": "user_stated"},
            ],
            "data_quality": {},
            "metrics": metrics,
            "robustness": {split: {"monte_carlo": {}, "cost_stress": {}, "sensitivity": {}}
                           for split in splits},
            "run_config": {"initial_capital": 1000, "slippage_value": 0},
        }
        for name, artifact in artifacts.items():
            (run / f"{name}.json").write_text(json.dumps(artifact), encoding="utf-8")

        def report():
            return subprocess.run(
                [sys.executable, "-m", "autobacktest", "report", run.name],
                cwd=workspace, env=dict(os.environ, PYTHONPATH=str(root)),
                capture_output=True, text=True,
            )

        yield run, rows, report
    finally:
        rmtree(workspace)


def _card(html, name):
    match = re.search(r'<div class="label">' + re.escape(name)
                      + r'</div><div class="value"><span class="[^"]*">([^<]*)</span>', html)
    assert match is not None, name
    return match[1]


def test_report_dashboard_and_markdown(synthetic_run):
    run, rows, report = synthetic_run
    result = report()
    assert result.returncode == 0, result.stderr
    html = (run / "report.html").read_text(encoding="utf-8")
    urls = re.findall(r'https?://[^"]+', html)
    assert urls == ["http://127.0.0.1:8537/?view=english",
                    "http://127.0.0.1:8537/?view=english&amp;embed=true"]
    assert 'id="tab-import-strategy"' in html
    assert html.count('role="tab"') == 11
    assert html.count("<svg ") >= 8
    assert all(f"{month} 2024" in html for month in ("January", "February", "March"))
    assert "No improvement run yet" in html
    assert html.index("FUNDING NOT MODELLED") < html.index("COSTS ARE ZERO") < html.index("<nav ")
    assert "Test split sealed" in html
    assert all(row["entry_time"] not in html for row in rows if row["split"] == "test")
    assert "98,765.00" not in html
    assert rows[-3]["entry_time"] in html
    assert "R analysis based on 40 of 40 trades" in html

    closed = [row for row in rows if row["status"] == "closed" and row["split"] != "test"]
    assert _card(html, "Net P&amp;L") == f'{sum(row["net_pnl"] for row in closed):,.2f}'
    assert _card(html, "Trades") == str(len(closed))
    assert _card(html, "Win rate") == f'{sum(row["net_pnl"] > 0 for row in closed) / len(closed):.1%}'
    assert _card(html, "Long P&amp;L") == f'{sum(row["net_pnl"] for row in closed if row["side"] == "long"):,.2f}'
    assert html.index("user_stated") < html.index("default_assumed")

    markdown = (run / "report.md").read_text(encoding="utf-8")
    assert markdown.startswith("COSTS ARE ZERO: net equals gross\n")
    assert "## Metrics" in markdown and "### TEST" in markdown
    (run / "data_quality.json").write_text('{"note": "probably"}', encoding="utf-8")
    failure = report()
    assert failure.returncode != 0 and "claim_check failed" in failure.stderr


def test_improvement_and_test_access(synthetic_run):
    run, rows, report = synthetic_run
    metrics = {"n_trades": 25, "net_pnl": 20, "expectancy": 0.8, "max_drawdown_depth": 10}
    comparison = {"baseline": metrics, "candidate": {**metrics, "net_pnl": 24.5}}
    test = {"baseline": metrics, "candidate": {**metrics, "net_pnl": 654321}}
    improvement = {
        "baseline_run": "synthetic",
        "mode": "default",
        "headline": "One change passed",
        "hypotheses": [{
            "id": "target", "observed": {"key": "expectancy", "value": 0.8},
            "mechanism": "Change the exit", "diff": {"exit.tp": 5},
            "predicted": {"metric": "expectancy", "direction": "up"},
            "falsifier": "Expectancy does not increase", "k": 1, "verdict": "ACCEPT",
            "splits": {"train": comparison, "validation": comparison, "test": test},
        }],
    }
    (run / "improvement.json").write_text(json.dumps(improvement), encoding="utf-8")
    access = run / "test_access.json"
    access.write_text(json.dumps({"opened": True, "run_id": "other", "split": "test"}), encoding="utf-8")
    result = report()
    assert result.returncode == 0, result.stderr
    html = (run / "report.html").read_text(encoding="utf-8")
    assert html.index("COSTS ARE ZERO") < html.index("One change passed") < html.index("<nav ")
    assert "ACCEPT" in html and "exit.tp" in html and "24.5" in html
    assert "654,321.00" not in html and "Test split sealed" in html

    access.write_text(json.dumps({"opened": True, "run_id": run.name, "split": "test"}), encoding="utf-8")
    result = report()
    assert result.returncode == 0, result.stderr
    html = (run / "report.html").read_text(encoding="utf-8")
    assert "Test split sealed" not in html
    assert "Test split metrics" in html and "98,765.00" in html and "654,321.00" in html
    assert all(row["entry_time"] in html for row in rows if row["split"] == "test")
    assert _card(html, "Trades") == "40"
