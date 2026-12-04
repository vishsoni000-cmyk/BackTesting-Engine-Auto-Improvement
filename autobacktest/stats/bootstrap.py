"""Percentile confidence intervals for the mean of chronological net R."""

from math import ceil

import numpy as np


def bootstrap_mean_ci(r, n_boot=10_000, seed=42, alpha=0.05, *, block_len=None):
    """Estimate an i.i.d. or circular block percentile interval for mean R.

    Trades are not guaranteed i.i.d. Pass a block length to sample consecutive
    observations together and preserve some short-range dependence.
    """
    values = np.asarray(r, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected a one-dimensional array of finite net R")
    if type(n_boot) is not int or n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("n_boot must be positive and alpha must be between zero and one")
    n = len(values)
    if block_len is not None and (type(block_len) is not int or not 1 <= block_len <= max(n, 1)):
        raise ValueError("block_len must be in the sample size range")
    result = dict(n=n, mean=float(values.mean()) if n else None, ci_low=None,
                  ci_high=None, prob_mean_gt_0=None, status="insufficient_sample")
    if n < 30:
        return result

    size = block_len or 1
    blocks, remainder = divmod(n, size)
    circular = np.concatenate((values, values[:size - 1]))
    windows = np.lib.stride_tricks.sliding_window_view(circular, size)
    block_sums = windows.sum(axis=1)
    partial_sums = windows[:, :remainder].sum(axis=1) if remainder else None
    draws = np.empty(n_boot)
    rng = np.random.default_rng(seed)
    width = blocks + bool(remainder)
    batch_size = max(1, 1_000_000 // width)
    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        indices = rng.integers(n, size=(end - start, width))
        totals = block_sums[indices[:, :blocks]].sum(axis=1)
        if remainder:
            totals += partial_sums[indices[:, -1]]
        draws[start:end] = totals / n
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    result.update(ci_low=float(lo), ci_high=float(hi),
                  prob_mean_gt_0=float(np.mean(draws > 0)), status="ok")
    return result


def net_r_intervals(r, *, block_len=None):
    """Return both intervals and use the circular block interval for the verdict."""
    values = np.asarray(r, dtype=float)
    if block_len is None:
        block_len = max(1, ceil(len(values) ** (1 / 3)))
    iid = bootstrap_mean_ci(values)
    block = bootstrap_mean_ci(values, block_len=block_len)
    if block["status"] == "insufficient_sample":
        verdict = "inconclusive (insufficient sample)"
    elif block["ci_low"] > 0:
        verdict = "edge supported"
    elif block["ci_high"] < 0:
        verdict = "negative (CI below 0)"
    else:
        verdict = "inconclusive (CI spans 0)"
    return {"iid": iid, "block": {**block, "block_len": block_len}, "verdict": verdict}


def trade_r_intervals(trades):
    """Summarize defined net R on completed trades ordered by entry time."""
    values = (trades.loc[trades["status"].eq("closed")]
              .sort_values("entry_time", kind="stable")["r_multiple"].to_numpy(dtype=float))
    return net_r_intervals(values[np.isfinite(values)])
