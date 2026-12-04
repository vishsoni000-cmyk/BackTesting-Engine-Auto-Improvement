import json
import subprocess
from importlib.metadata import PackageNotFoundError, version

import pytest

from autobacktest import provenance
from autobacktest.engine import BacktestEngine
from autobacktest.journal import write_journal
from test_journal import Planned, sample


def test_journal_preserves_run_revision_on_export(tmp_path, monkeypatch):
    expected = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=provenance.Path(__file__).parent, text=True
    ).strip()
    run = BacktestEngine().run(sample(), Planned())
    assert run.journal["git_sha"].split()[0] == expected
    try:
        expected_version = version("backtesting-engine-auto-improvement")
    except PackageNotFoundError:
        expected_version = "source checkout"
    assert run.journal["engine_version"] == expected_version

    monkeypatch.setattr("autobacktest.journal.journal_provenance", lambda: pytest.fail("re-stamped"))
    path = tmp_path / "report.html"
    write_journal(path, [("BTC", run)])
    payload, _ = json.JSONDecoder().raw_decode(path.read_text(encoding="utf-8").split("const runs=", 1)[1])
    assert payload[0]["git_sha"] == run.journal["git_sha"]
    assert payload[0]["engine_version"] == run.journal["engine_version"]


def test_installed_package_without_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "__file__", str(tmp_path / "src/autobacktest/provenance.py"))
    assert provenance.journal_provenance()["git_sha"] == "unavailable"
