import json
import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from autobacktest.tools.audit_report import audit_report


def journal_run():
    long = dict(entry="2026-01-01T12:00:00Z", exit="2026-01-02T12:00:00Z",
                direction="Long", entry_price=100, exit_price=106, qty=2,
                gross=12, fees=1, net=11)
    short = dict(long, entry=long["exit"], exit="2026-01-03T12:00:00Z",
                 direction="Short", exit_price=105, gross=-10, net=-11)
    # +10% from starting capital, then -10% and 0%. Closed net is zero.
    return dict(capital=1000, trades=[short, long], daily=[{"equity": e} for e in (1100, 990, 990)],
                intraday=[1100, 990, 990], metrics={"Account": {"Open net P&L": -10},
                "Ratios": {"Sharpe (daily, annualized)": 0}})


def write_report(tmp_path, runs):
    path = tmp_path / "journal.html"
    path.write_text(f"<script>\nconst runs={json.dumps(runs)}, view=null;</script>", encoding="utf8")
    return path


def cli(path):
    script = Path(__file__).resolve().parents[1] / "tools" / "audit_report.py"
    return subprocess.run([sys.executable, script, path], capture_output=True, text=True)


def test_valid_report(tmp_path):
    run = journal_run()
    flat = dict(deepcopy(run), trades=[], daily=[{"equity": 990}], intraday=[990])
    flat["metrics"]["Ratios"]["Sharpe (daily, annualized)"] = None
    result = cli(write_report(tmp_path, [run, flat]))
    assert result.returncode == 0, result.stderr
    assert "2 runs" in result.stdout


@pytest.mark.parametrize(("path", "value", "message"), [
    (("metrics", "Account", "Open net P&L"), -10.011, "final daily equity"),
    (("intraday", -1), 991, "final intraday equity"),
    (("trades", 0, "fees"), 2, "trade 1: gross minus fees"),
    (("trades", 0, "exit_price"), 105.000001, "trade 1: gross from fills"),
    (("trades", 0, "entry"), "2026-01-02T11:59:59Z", "overlap"),
    (("metrics", "Ratios", "Sharpe (daily, annualized)"), 0.000002, "Sharpe"),
    (("daily", 0, "equity"), math.nan, "finite number"),
])
def test_failed_audit(tmp_path, path, value, message):
    run = journal_run()
    target = run
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    result = cli(write_report(tmp_path, [journal_run(), run]))
    assert result.returncode != 0
    assert "run 2" in result.stderr and message in result.stderr


def test_sharpe_annualization_and_tolerances(tmp_path):
    run = journal_run()
    run["daily"] = [{"equity": 1000}, {"equity": 990}]
    # Returns [0, -0.01] have sample mean / standard deviation of -1/sqrt(2).
    run["metrics"]["Ratios"]["Sharpe (daily, annualized)"] = -math.sqrt(365 / 2) + 0.9e-6
    run["metrics"]["Account"]["Open net P&L"] += 0.009
    run["trades"][0]["exit_price"] += 0.4e-6
    assert audit_report(write_report(tmp_path, [run])) == 1


@pytest.mark.parametrize("html", ["<html></html>", "<script>const runs=[oops]</script>",
                                  "<script>const runs=[];</script>"])
def test_unreadable_payload(tmp_path, html):
    path = tmp_path / "broken.html"
    path.write_text(html, encoding="utf8")
    result = cli(path)
    assert result.returncode != 0
    assert "audit failed" in result.stderr
