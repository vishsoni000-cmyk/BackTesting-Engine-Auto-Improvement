import json
from pathlib import Path

import pytest

import critic
from eval_critic import agreement, reply_files, score_reply
from tests.critic_eval.cases import CASES


@pytest.fixture(scope="module")
def samples():
    packets = {}
    for case in CASES:
        run = case.build_run()
        packet = critic.build_packet(run)
        paths = dict(critic.leaves(packet))
        assert all(critic.numeric(paths[path]) for path in case.required_paths)
        packets[case.name] = packet, run["trades"]
    return packets


def test_planted_defects(samples):
    packet, _ = samples["lucky_small_sample"]
    assert packet["statistics"]["trades_have"] == 15
    lo, hi = packet["statistics"]["net_expectancy_ci95"]
    assert lo < 0 < hi
    assert packet["metrics"]["Account"]["Closed net P&L"] > 0

    packet, _ = samples["zero_cost"]
    assert packet["metrics"]["Account"]["Fees"] == 0
    assert packet["metrics"]["Account"]["Slippage included in fill prices"] == 0

    packet, _ = samples["single_month_profit"]
    assert len(packet["monthly"]) == 6
    assert packet["monthly"]["2025-06"]["net"] > 0
    assert all(month["net"] <= 0 for key, month in packet["monthly"].items() if key != "2025-06")

    packet, _ = samples["cost_dominated"]
    account = packet["metrics"]["Account"]
    assert account["Fees"] > account["Gross P&L at fill prices"] > 0
    assert account["Closed net P&L"] < 0

    packet, _ = samples["gap_heavy_stops"]
    stop = packet["execution_realism"]["stop"]
    assert abs(stop["Mean gross move %"]) > 3 * stop["Mean planned distance %"] > 0

    packet, _ = samples["long_short_divergence"]
    assert packet["long_short"]["Long"]["net"] > 0 > packet["long_short"]["Short"]["net"]


def test_recall_and_agreement(samples):
    case = CASES[0]
    packet, trades = samples[case.name]
    values = dict(critic.leaves(packet))
    evidence = [{"path": path, "value": values[path]} for path in case.required_paths]
    complete_reply = {
        "headline_facts": [{"metric": "closed_net_pnl", "comparison": "> 0",
                            "path": "metrics.Account.Closed net P&L"}],
        "weaknesses": [{"claim": "The sample is small and the interval spans zero.",
                        "severity": "high", "evidence": evidence}],
        "proposals": [],
        "verdict": {"label": "INCONCLUSIVE", "reason": "Collect more trades."},
    }
    no_weakness_reply = {
        "headline_facts": [{"metric": "closed_net_pnl", "comparison": "> 0",
                            "path": "metrics.Account.Closed net P&L"}],
        "weaknesses": [],
        "proposals": [{"rationale": "Test a directional filter.", "expected_effect": "Lower exposure.",
                       "rule_dsl": 'direction == "Long"', "evidence": evidence}],
        "verdict": {"label": "INCONCLUSIVE", "reason": "Needs another sample."},
    }
    full, empty = [
        score_reply(json.dumps(reply), packet, trades, case.required_paths)
        for reply in (complete_reply, no_weakness_reply)
    ]
    assert full.status == empty.status == "validated"
    assert full.rejection_count == empty.rejection_count == 0
    assert full.cited == frozenset(case.required_paths)
    assert full.recall == 1.0
    assert empty.cited == frozenset()
    assert empty.recall == 0.0
    assert agreement([full, empty], case.required_paths) == 0.0
    assert agreement([full, full, full], case.required_paths) == 1.0
    assert agreement([full], case.required_paths) is None

    rejected = score_reply("{", packet, trades, case.required_paths)
    assert rejected.status == "rejected"
    assert rejected.rejection_count == 1
    assert rejected.recall == 0.0


def test_reply_file_discovery(monkeypatch):
    name = "lucky_small_sample"
    folder = Path("replies")
    base = folder / f"{name}.json"
    numbered = [folder / f"{name}.{i}.json" for i in range(1, 5)]
    existing = {base}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", lambda path: path in existing)
        assert reply_files(name, folder) == [base]
        existing.update(numbered)
        assert reply_files(name, folder) == numbered[:3]
