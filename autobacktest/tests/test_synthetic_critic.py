import pytest

from tools.make_synthetic import PLANTED_HOUR, null_control, replay


@pytest.mark.parametrize("seed", range(1, 6))
def test_planted_flaw_detected_and_adopted(tmp_path, seed):
    result = replay(tmp_path, seed, planted=True)
    critic = result["critic"]
    assert critic["source"] == "rule_based_fallback"
    assert not critic["rejections"]
    path = f"splits.train.breakdowns.hour_of_day.{PLANTED_HOUR}.mean_r"
    assert any(item["path"] == path for weakness in critic["accepted"]["weaknesses"] for item in weakness["evidence"])
    assert result["selected_rule"] == {"kind": "hour_set", "mode": "allow", "hours": [PLANTED_HOUR]}
    assert result["adopted"]
    assert all(result["trials"][0]["gates"].values())
    assert result["test_selected"]["mean_r_ci"]["block"]["ci_low"] > 0
    report = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "SYNTHETIC DATA - validation of the critic, not market evidence" in report
    assert "Mean R with 95% CI" in report


def test_null_control_false_adoption_rate(tmp_path):
    result = null_control(tmp_path, development_only=True)
    assert result["number_of_runs"] == 20
    assert result["false_adoptions"] <= 2
