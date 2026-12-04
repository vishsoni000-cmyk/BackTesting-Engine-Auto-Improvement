import copy
import json
from pathlib import Path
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
    return build_packet({"trades": trades, "review": [], "metrics": {"Account": {"Closed net P&L": 0}}}), trades


@pytest.fixture
def reply():
    evidence = [{"path": "statistics.trades_have", "value": 3}]
    return {"headline_facts": [{"metric": "closed_net_pnl", "comparison": "== 0",
                                "path": "metrics.Account.Closed net P&L"}],
            "weaknesses": [{"claim": "Only three trades.", "severity": "high", "evidence": evidence}],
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


@pytest.fixture(scope="module")
def profitability_checks():
    folder = Path(__file__).resolve().parent
    html = (folder / "examples" / "reports" / "BTCUSDT-hourly-channel-close-confirmed-cost-stress.html").read_text(encoding="utf-8")
    run = load_run(html)
    packet = build_packet(run)
    response = json.loads((folder / "examples" / "last_run" / "critic_response.json").read_text(encoding="utf-8-sig"))
    accepted = validate(response, packet, run["trades"])
    proposed = copy.deepcopy(response)
    proposed["headline_facts"][0]["comparison"] = "> 0"
    rejected = validate(proposed, packet, run["trades"])
    return html, run["review"], accepted, rejected


def test_profitability_uses_signed_run_value(profitability_checks):
    _, _, accepted, rejected = profitability_checks
    assert accepted["status"] == "validated"
    fact, = accepted["verified_facts"]
    assert fact["sentence"] == "The strategy lost money after costs."
    assert fact["path"] == "metrics.Account.Closed net P&L"
    assert fact["value"] == pytest.approx(-935.8368001250778)
    assert rejected["status"] == "rejected"
    assert rejected["verified_facts"] == []
    assert rejected["rejections"] == [
        "headline_facts[0]: metrics.Account.Closed net P&L — Closed net P&L was −935.84 USDT, "
        "so the proposed comparison > 0 failed."]


def test_profitability_report(profitability_checks):
    html, review, accepted, rejected = profitability_checks
    good = render(html, accepted, review).split('<section id="ai-critic">')[1].split("</section>")[0]
    facts, interpretations = good.split("<h3>Qualitative interpretations</h3>")
    assert "Verified headline facts" in facts and "The strategy lost money after costs." in facts
    assert "Closed net P&amp;L was −935.84 USDT" in facts
    assert "<code>metrics.Account.Closed net P&amp;L</code>" in facts
    assert accepted["response"]["verdict"]["label"] in interpretations
    bad = render(html, rejected, review)
    assert "The strategy was profitable after costs." not in bad
    assert "Verified headline facts" not in bad
    assert "metrics.Account.Closed net P&amp;L — Closed net P&amp;L was −935.84 USDT" in bad
    assert "proposed comparison &gt; 0 failed." in bad


def test_real_path_for_wrong_metric_is_rejected(reply, sample):
    reply["headline_facts"][0]["path"] = "statistics.trades_have"
    result = validate(reply, *sample)
    assert result["status"] == "rejected"
    assert "requires evidence path metrics.Account.Closed net P&L" in result["rejections"][0]


def test_positive_closed_pnl(reply, sample):
    packet, trades = sample
    packet = dict(packet, metrics={"Account": {"Closed net P&L": 12}})
    reply["headline_facts"][0]["comparison"] = "> 0"
    result = validate(reply, packet, trades)
    assert result["status"] == "validated"
    assert result["verified_facts"][0]["sentence"] == "The strategy was profitable after costs."
