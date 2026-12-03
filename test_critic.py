import json
import math

import pytest

from critic import build_packet, check_reply, load_run, render, validate


@pytest.fixture(scope="module")
def sample():
    trades = []
    for i, gross in enumerate((-2, 1, 4)):
        trades.append({"gross": gross, "net": gross - 1, "entry_price": 100,
                       "exit_price": 100 + gross, "qty": 1, "R": (gross - 1) / 3,
                       "entry": f"2025-02-0{i+1}T14:00:00+02:00",
                       "exit": "2025-02-05T00:00:00Z", "direction": "Long",
                       "range_pct": i, "volume_ratio": 2, "stop": 97})
    return build_packet({"trades": trades, "review": [], "metrics": {}}), trades


@pytest.fixture
def reply():
    evidence = [{"path": "statistics.trades_have", "value": 3}]
    return {"weaknesses": [{"claim": "Only three trades.", "severity": "high", "evidence": evidence}],
            "proposals": [{"rule_dsl": 'direction == "Long" AND entry_hour_utc == 12',
                           "rationale": "Restrict entry time.", "expected_effect": "Test exposure.",
                           "evidence": evidence}],
            "verdict": {"label": "INCONCLUSIVE", "reason": "Sample is small."}}


def test_valid(reply, sample):
    result = validate(reply, *sample)
    assert result["status"] == "validated"
    assert result["previews"][0]["kept_trades"] == 3


@pytest.mark.parametrize("case,reason", [("fabricated", "unsupported number"),
                         ("path", "unresolved packet path"), ("field", "look-ahead field"),
                         ("count", "More than 3"), ("promising", "includes 0"),
                         ("value", "disagrees")])
def test_rejections(reply, sample, case, reason):
    if case == "fabricated":
        reply["weaknesses"][0]["claim"] = "Profit was 72,345.16."
    elif case == "path":
        reply["weaknesses"][0]["evidence"][0]["path"] = "statistics.missing"
    elif case == "field":
        reply["proposals"][0]["rule_dsl"] = "mfe >= 100"
    elif case == "count":
        reply["proposals"] *= 4
    elif case == "promising":
        reply["verdict"]["label"] = "PROMISING"
    else:
        reply["weaknesses"][0]["evidence"][0]["value"] = -3
    result = validate(reply, *sample)
    assert result["status"] == "rejected"
    assert any(reason in msg for msg in result["rejections"])


def test_warning(reply, sample):
    reply["proposals"][0]["rule_dsl"] = "range_pct >= 2"
    result = validate(reply, *sample)
    assert result["status"] == "validated" and result["warnings"]
    assert result["previews"] == [{"proposal_index": 0, "kept_trades": 1, "kept_net": 3,
                                   "label": "in-sample preview, NOT evidence"}]


def test_three_trade_arithmetic(sample):
    packet, _ = sample
    stats = packet["statistics"]
    # Gross [-2,1,4], net [-3,0,3]: means 1 and 0, both sample SDs 3.
    # Each extreme bootstrap mean occurs with probability (1/3)^3 > .025.
    assert stats["net_expectancy_ci95"] == [-3, 3]
    assert stats["gross_expectancy_ci95"] == [-2, 4]
    assert stats["gross_expectancy"] == 1 and stats["net_expectancy"] == 0
    assert stats["gross_t_stat"] == pytest.approx(1 / (3 / math.sqrt(3)))
    assert stats["net_t_stat"] == 0 and stats["sd_R"] == 1
    assert stats["trades_needed_for_0.1R"] == pytest.approx(784)
    # Turnover = (100+98)+(100+101)+(100+104) = 603. Gross = 3.
    stress = packet["cost_stress"]
    assert stress["break_even_fee_bps"] == pytest.approx(3 / 603 * 10000)
    assert [r["Fee (bps per side)"] for r in stress["rows"]] == [0, 2, 5, 10, 20]
    for row in stress["rows"]:
        assert row["Closed net P&L"] == pytest.approx(3 - 603 * row["Fee (bps per side)"] / 10000)


def test_render_preserves_scripts_and_escapes(reply, sample):
    script = '<script>const runs=[{"review":["engine"]}];</script>'
    html = "<main></main>" + script
    reply["weaknesses"][0]["claim"] = "<script>alert(1)</script>"
    result = validate(reply, *sample)
    rendered = render(html, result, load_run(html)["review"])
    assert rendered.startswith('<main></main><section id="ai-critic">') and rendered.endswith(script)
    assert "&lt;script&gt;" in rendered and "Rule-based review" in rendered


def test_malformed_reply(sample):
    assert "Invalid JSON" in check_reply("no JSON", *sample)["rejections"][0]
    result = check_reply(json.dumps({"verdict": {"label": [], "reason": 0}}), *sample)
    assert result["status"] == "rejected" and len(result["rejections"]) >= 4
