import numpy as np
import pytest

from autobacktest.stats.bootstrap import bootstrap_mean_ci, net_r_intervals


@pytest.mark.parametrize("block", [None, 7])
def test_intervals_are_seeded_and_contain_the_mean(block):
    values = np.random.default_rng(3).normal(0.2, 1, 150)
    first = bootstrap_mean_ci(values, block_len=block)
    assert first == bootstrap_mean_ci(values, block_len=block)
    assert first["ci_low"] < first["mean"] < first["ci_high"]


def test_interval_narrows_with_more_trades():
    sample = np.linspace(-1, 1, 32)
    small, large = [net_r_intervals(np.tile(sample, times))["block"] for times in (2, 20)]
    assert large["ci_high"] - large["ci_low"] < small["ci_high"] - small["ci_low"]


def test_small_sample_keeps_point_estimate():
    result = bootstrap_mean_ci([1, 2, 3])
    assert result == dict(n=3, mean=2.0, ci_low=None, ci_high=None, prob_mean_gt_0=None,
                          status="insufficient_sample")


def test_positive_and_shuffled_zero_mean_samples():
    rng = np.random.default_rng(12)
    positive = net_r_intervals(rng.uniform(0.1, 1, 80))
    assert positive["block"]["ci_low"] > 0
    assert positive["block"]["prob_mean_gt_0"] == 1
    balanced = net_r_intervals(rng.permutation(np.tile([-1, 1], 40)))
    assert balanced["block"]["ci_low"] < 0 < balanced["block"]["ci_high"]
    assert balanced["verdict"] == "inconclusive (CI spans 0)"
