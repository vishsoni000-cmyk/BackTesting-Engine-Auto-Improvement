import json
from pathlib import Path

import critic
from autobacktest import cli, pipeline


ROOT = Path(__file__).resolve().parents[2]


def test_pipeline_opens_test_once_after_freeze(tmp_path, monkeypatch):
    actual_get_split = pipeline.get_split
    accesses = []

    def watch(bars, name, **kwargs):
        if name == "test":
            assert (tmp_path / "frozen_rule.json").is_file()
            accesses.append(name)
        return actual_get_split(bars, name, **kwargs)

    def unexpected_request(*args, **kwargs):
        raise AssertionError("The default pipeline must not contact the network")

    monkeypatch.setattr(pipeline, "get_split", watch)
    monkeypatch.setattr(critic, "fetch_reply", unexpected_request)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CRITIC_MODEL", raising=False)
    assert cli.main(["pipeline", "--card", str(ROOT / "spec.json"), "--data", str(ROOT / "btc_1h.csv"),
                     "--out", str(tmp_path)]) == 0
    assert accesses == ["test"]
    assert json.loads((tmp_path / "test_access.json").read_text()) == {"count": 1}
    packet = json.loads((tmp_path / "critic_packet.json").read_text())
    assert set(packet["splits"]) == {"train", "validation"}
    assert "test_selected" in packet["post_freeze"]
    assert "post_freeze" not in (tmp_path / "critic_prompt.md").read_text()
    assert "LLM critique: pending" in (tmp_path / "report.html").read_text(encoding="utf-8")
    review = json.loads((tmp_path / "critic_validated.json").read_text())
    assert review["source"] == "rule_based_fallback"


def test_pipeline_rejects_unresolved_values_and_out_of_scope_rules():
    packet = {"schema": "entry_filter_review_v1", "metrics": {"fills": 35}}
    evidence = [{"path": "metrics.fills", "value": 35}]
    reply = {
        "weaknesses": [
            {"summary": "Review the sample size.", "evidence": evidence},
            {"summary": "Unsupported statement.", "evidence": [{"path": "test.mean", "value": 2}]},
        ],
        "proposals": [
            {"summary": "Keep a specific entry hour.", "evidence": evidence,
             "rule": {"kind": "hour_set", "mode": "allow", "hours": [3]}},
            {"summary": "Change position sizing.", "evidence": evidence,
             "rule": {"kind": "sizing", "value": 0.2}},
            {"summary": "Test a timing filter.", "evidence": [{"path": "metrics.fills", "value": 25}],
             "rule": {"kind": "hour_set", "mode": "allow", "hours": [3]}},
        ],
    }
    result = critic.check_reply(json.dumps(reply), packet)
    assert result["status"] == "rejected"
    assert result["accepted"] == {key: value[:1] for key, value in reply.items()}
    assert any("unresolved" in reason for reason in result["rejections"])
    assert any("disagrees" in reason for reason in result["rejections"])
    assert any("allowed" in reason for reason in result["rejections"])
