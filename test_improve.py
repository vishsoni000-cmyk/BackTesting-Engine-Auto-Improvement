from unittest.mock import Mock

import pytest

from improve import encoded, freeze, measure, parse_rule, verdict


def trade(i, net, keep):
    timestamp = f"2025-01-{i:02d}T00:00:00Z"
    return dict(entry=timestamp, exit=timestamp, net=net, direction="Long" if keep else "Short")


@pytest.fixture(scope="module")
def example():
    values = [10, -20, -10, 5, 20, -5]
    mask = [True, True, False, False, True, True]
    trades = [trade(i, v, k) for i, (v, k) in enumerate(zip(values, mask), 1)]
    trades.append(dict(entry=trades[0]["entry"], exit=None, net=999, direction="Long"))
    clauses, errors = parse_rule('direction == "Long"')
    assert not errors
    return measure(reversed(trades), 100, clauses)


def test_six_trade_equity_and_expectancy(example):
    # Before: sum=0, winners=35, losses=35. Equity 100,110,90,80,85,105,100.
    # After: sum=5, winners=30, losses=25. Equity 100,110,90,110,105.
    # Thus the worst peak-to-trough drops are 30/110 and 20/110.
    before, after = example["baseline"], example["rule"]
    assert before == pytest.approx(dict(count=6, net=0, expectancy=0, profit_factor=35/35,
                                        win_pct=50, max_drawdown_pct=100*30/110))
    assert after == pytest.approx(dict(count=4, net=5, expectancy=5/4, profit_factor=30/25,
                                       win_pct=50, max_drawdown_pct=100*20/110))
    assert example["delta_expectancy"] == 5/4 - 0/6
    assert (example["skipped_count"], example["skipped_net"]) == (2, -10 + 5)


def test_halves_by_entry_time(example):
    # First half sums: -20 overall, -10 kept. Second half: 20 overall, 15 kept.
    for half, baseline, rule in zip(example["halves"], [-20/3, 20/3], [-10/2, 15/2]):
        assert half == pytest.approx(dict(baseline=baseline, rule=rule, delta=rule-baseline))


@pytest.fixture(scope="module")
def strong_window():
    # Keeping three +10s and removing three -10s raises expectancy in each half.
    values = [10, -10, 10, -10, 10, -10]
    return measure([trade(i, v, v > 0) for i, v in enumerate(values, 1)], 100,
                   parse_rule('direction == "Long"')[0])


def test_inconclusive_when_ci_crosses_zero(example, strong_window):
    assert example["delta_expectancy"] > 0
    assert example["delta_ci95"][0] < 0 < example["delta_ci95"][1]
    assert verdict(example, strong_window) == "INCONCLUSIVE"


def test_holdout_required_for_pass(strong_window):
    assert verdict(strong_window, strong_window) == "PASS"
    assert verdict(strong_window, None) == "INCONCLUSIVE"


@pytest.mark.parametrize("delta", [0, -1])
def test_nonpositive_delta_fails_on_either_window(strong_window, delta):
    losing = dict(strong_window, delta_expectancy=delta)
    assert verdict(losing, None) == "FAIL"
    assert verdict(strong_window, losing) == "FAIL"


def test_changed_rule_requires_new_trial(monkeypatch):
    # In-memory file so this test cannot touch the actual frozen registration.
    path = Mock()
    path.exists.return_value = False
    writer = Mock()
    monkeypatch.setattr("improve.write_atomic", writer)
    old = freeze(path, "range_pct > 1", "data", "time1", False)
    path.exists.return_value = True
    path.read_bytes.return_value = encoded(old).encode()
    assert freeze(path, "range_pct > 1", "data", "time2", False) == old
    with pytest.raises(ValueError, match="--new-trial"):
        freeze(path, "range_pct > 2", "data", "time2", False)
    assert writer.call_count == 1
    new = freeze(path, "range_pct > 2", "data", "time2", True)
    assert new["rule_hash"] != old["rule_hash"]
    assert writer.call_count == 2
