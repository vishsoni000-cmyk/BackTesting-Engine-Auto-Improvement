"""Validate paired strategy hypotheses across chronological holdouts."""

import json
import os
import re
from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from math import erf, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist
from tempfile import NamedTemporaryFile
from time import sleep

import numpy as np
import pandas as pd
import yaml

if __package__:
    from .costs import _nonnegative
    from .engine import run_backtest
    from .metrics import _BOOTSTRAP_SEED, _equity_metrics, _finite, _profit_factor
    from .spec import AssumptionsLedger, StrategySpec, _field_paths
    from .splits import _access_lock
    from .stats.bootstrap import net_r_intervals
else:
    from costs import _nonnegative
    from engine import run_backtest
    from metrics import _BOOTSTRAP_SEED, _equity_metrics, _finite, _profit_factor
    from spec import AssumptionsLedger, StrategySpec, _field_paths
    from splits import _access_lock
    from stats.bootstrap import net_r_intervals


_CONFIG_PATH = Path(__file__).with_name("config") / "validator.yaml"
_TRIALS_PATH = Path(__file__).with_name("trials.json")
_FOLDS = 4
_BOOTSTRAP_RESAMPLES = 10_000
_MIN_OOS_TRADES = 100
_ALPHA = 0.05
_EULER_GAMMA = 0.5772156649015329

# The run command records these fields in its assumptions.
_MAX_DD_WORSEN_PCT = 0.0
_TEST_ALPHA = _ALPHA
_MIN_TEST_TRADES = 30


def _write_json(path, value):
    output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            json.dump(value, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        for attempt in range(4):
            try:
                temporary_path.replace(path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 3:
                    raise
                sleep(0.02 * (attempt + 1))
    finally:
        temporary_path.unlink(missing_ok=True)


def _path_key(container, part, path):
    if isinstance(container, MutableMapping) and part in container:
        return part
    if isinstance(container, list) and part.isascii() and part.isdecimal():
        index = int(part)
        if index < len(container):
            return index
    raise ValueError(f"Unknown diff path: {path!r}")


def _diff_parts(path):
    return re.sub(r"\[([0-9]+)\](?=\.|\[|$)", r".\1", path).split(".")


def _diff_location(values, parts, path):
    container = values
    for part in parts[:-1]:
        container = container[_path_key(container, part, path)]
    return container, _path_key(container, parts[-1], path)


def _apply_diff(spec, diff, *, assumed=False):
    values = deepcopy(dict(spec)) if isinstance(spec, Mapping) else asdict(spec)
    if not isinstance(spec, Mapping) and values["execution"] is None:
        del values["execution"]
    changes = []
    for path, value in diff.items():
        parts = _diff_parts(path)
        _diff_location(values, parts, path)
        changes.append((parts, path, value))

    for parts, path, value in sorted(changes, key=lambda change: len(change[0])):
        container, key = _diff_location(values, parts, path)
        container[key] = deepcopy(value)
    if changes:
        valid_paths = {path for name, value in values.items() if name != "sources"
                       for path, _, _ in _field_paths(name, value)}
        changed_parts = [parts for parts, path, _ in changes if parts[0] != "sources"]
        values["sources"] = {
            path: source for path, source in values["sources"].items()
            if path in valid_paths or not any(
                _diff_parts(path)[:len(parts)] == parts for parts in changed_parts
            )
        }
        if assumed:
            for path in valid_paths:
                if _diff_parts(path) in changed_parts:
                    values["sources"][path] = "default_assumed"
    return StrategySpec.from_dict(values)


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _record_trials(data_hash, size):
    override = os.getenv("AUTOBACKTEST_TRIALS_PATH")
    path = Path(override) if override else _TRIALS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with _access_lock(path.with_suffix(".lock")):
        try:
            counts = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            counts = {}
        previous = counts.get(data_hash, 0)
        counts[data_hash] = previous + size
        _write_json(path, counts)
    return range(previous + 1, previous + size + 1)


def _log_hypotheses(run_dir, data_hash, hypotheses):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "hypotheses_log.json"
    with _access_lock(run_dir / ".validation.lock"):
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            entries = []
        counts = _record_trials(data_hash, len(hypotheses))
        entries.extend({"k": k, "hypothesis": hypothesis} for k, hypothesis in zip(counts, hypotheses))
        _write_json(path, entries)
    return counts


def _run_slice(spec, bars, config, capital):
    trades, equity = run_backtest(spec, bars, config, initial_capital=capital)
    closed = trades.loc[trades["status"].eq("closed")]
    depth, _, sharpe, _ = _equity_metrics(equity, config.get("periods_per_year"))
    pnl = closed["net_pnl"].to_numpy(dtype=float)
    multiples = closed["r_multiple"].to_numpy(dtype=float)
    defined = multiples[np.isfinite(multiples)]
    metrics = {
        "net_pnl": float(pnl.sum()),
        "expectancy": float(pnl.mean()) if len(pnl) else None,
        "expectancy_r": float(defined.mean()) if len(defined) else None,
        "profit_factor": _finite(_profit_factor(pnl)),
        "max_drawdown": depth,
        "sharpe": sharpe,
        "win_rate": float(np.mean(pnl > 0)) if len(pnl) else None,
        "closed_trades": len(closed),
        "open_trades": len(trades) - len(closed),
    }
    return metrics, closed.set_index("entry_time")["r_multiple"].astype(float), equity


def _paired_diff(baseline, candidate):
    entries = baseline.index.union(candidate.index).sort_values()
    return (
        candidate.reindex(entries, fill_value=0.0) - baseline.reindex(entries, fill_value=0.0)
    ).to_numpy(dtype=float)


def _table(pair, start, end):
    intervals = {}
    for name, (_, returns, _) in zip(("baseline", "candidate"), pair):
        values = returns.sort_index(kind="stable").to_numpy()
        intervals[name] = net_r_intervals(values[np.isfinite(values)])
    return {
        "start_bar": start,
        "end_bar_exclusive": end,
        "baseline": pair[0][0],
        "candidate": pair[1][0],
        "mean_r": intervals,
    }


def _bootstrap_ci(diff):
    if not len(diff) or not np.isfinite(diff).all():
        return {"lower": None, "upper": None}
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    means = np.empty(_BOOTSTRAP_RESAMPLES)
    chunk_size = max(1, 1_000_000 // len(diff))
    for start in range(0, len(means), chunk_size):
        chunk = means[start:start + chunk_size]
        sample = rng.choice(diff, size=(len(chunk), len(diff)), replace=True)
        chunk[:] = sample.mean(axis=1)
    lower, upper = np.quantile(means, [_ALPHA / 2, 1 - _ALPHA / 2])
    return {"lower": float(lower), "upper": float(upper)}


def _deflated_probability(diff, trials):
    centered = diff - diff.mean()
    variance = np.mean(centered ** 2)
    if variance == 0:
        return float(diff.mean() > 0)
    standardized = centered / sqrt(variance)
    skew = np.mean(standardized ** 3)
    kurtosis = np.mean(standardized ** 4)
    sharpe = float(diff.mean() / diff.std(ddof=1))
    null_error = 1 / sqrt(len(diff) - 1)
    hurdle = 0.0
    if trials > 1:
        normal = NormalDist()
        hurdle = null_error * (
            (1 - _EULER_GAMMA) * -normal.inv_cdf(1 / trials)
            + _EULER_GAMMA * -normal.inv_cdf(np.exp(-1) / trials)
        )
    adjustment = 1 - skew * sharpe + (kurtosis - 1) * sharpe ** 2 / 4
    if adjustment <= 0:
        return float(sharpe > hurdle)
    z = (sharpe - hurdle) / (null_error * sqrt(adjustment))
    return (1 + erf(z / sqrt(2))) / 2


def _pooled_drawdown(folds, side, capital):
    levels = [np.array([capital])]
    for pair in folds:
        values = pair[side][2]["equity"].to_numpy(dtype=float)
        if len(values):
            levels.append(levels[-1][-1] + (values - capital))
    equity = np.concatenate(levels)
    return float((np.maximum.accumulate(equity) - equity).max())


def _verdict(diff, interval, drawdown, test, limit, trials, min_test_trades=_MIN_TEST_TRADES):
    if len(diff) < _MIN_OOS_TRADES or test[1][0]["closed_trades"] < min_test_trades:
        return "INCONCLUSIVE", None
    baseline, candidate = (result[0]["expectancy"] for result in test)
    if (
        interval["lower"] is None
        or interval["lower"] <= 0
        or drawdown[1] > drawdown[0] * (1 + limit)
        or baseline is None
        or candidate is None
        or candidate < baseline
    ):
        return "REJECT", None
    probability = _deflated_probability(diff, trials)
    return ("ACCEPT" if probability >= 1 - _ALPHA else "INCONCLUSIVE"), probability


def _acceptance_gates(diff, interval, drawdown, test, limit, min_test_trades, probability):
    lower = interval["lower"]
    test_count = test[1][0]["closed_trades"]
    baseline, candidate = (result[0]["expectancy"] for result in test)
    dd_limit = drawdown[0] * (1 + limit)
    confidence = 1 - _ALPHA

    def fmt(value, precision):
        return "unavailable" if value is None else format(value, precision)

    checks = (
        ("Pooled out-of-sample CI lower bound", lower is not None and lower > 0,
         f"{fmt(lower, '.3f')} R. Must be above zero."),
        ("Pooled out-of-sample trades", len(diff) >= _MIN_OOS_TRADES,
         f"{len(diff)} trades. Minimum {_MIN_OOS_TRADES}."),
        ("Test-split trades", test_count >= min_test_trades,
         f"{test_count} trades. Minimum {min_test_trades}."),
        ("Drawdown worsening", drawdown[1] <= dd_limit,
         f"{drawdown[1]:,.2f} USDT versus a limit of {dd_limit:,.2f} USDT."),
        ("Test expectancy", baseline is not None and candidate is not None and candidate >= baseline,
         f"Candidate {fmt(candidate, ',.2f')} USDT versus baseline {fmt(baseline, ',.2f')} USDT."),
        ("Deflated check", probability is not None and probability >= confidence,
         "Skipped because a prerequisite gate failed." if probability is None else
         f"{probability:.1%}. Minimum {confidence:.1%}."),
    )
    return [{"name": name, "passed": passed, "detail": detail} for name, passed, detail in checks]


def _walk_forward_edges(bar_count, gap):
    test_start = 4 * bar_count // 5
    edges = np.linspace(0, test_start - gap, _FOLDS + 2, dtype=int)
    if any(edges[i] <= gap for i in range(1, _FOLDS + 1)) or np.any(np.diff(edges) < 2):
        raise ValueError("Insufficient bars for four walk-forward folds and the purge gap")
    return edges, test_start


def validate(baseline_spec, candidate_diff, df, cost_cfg, run_id, *, data_path=None):
    """Validate one diff or a batch of diffs with a single final holdout pass.

    Use the run configuration's capital, costs, annualization, and funding.
    Supply the original OHLCV file as data_path when it differs from bars.csv.
    """
    capital = cost_cfg["initial_capital"]
    if isinstance(capital, bool) or not isfinite(capital) or capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    periods = cost_cfg.get("periods_per_year")
    if periods is not None and (type(periods) is not int or periods <= 0):
        raise ValueError("periods_per_year must be a positive integer")
    if not isinstance(run_id, str) or not run_id or run_id in {".", ".."} or any(
        char in run_id for char in "/\\:"
    ):
        raise ValueError("run_id must be a run directory name")
    run_dir = Path("runs") / run_id
    path = Path(data_path) if data_path is not None else run_dir / "bars.csv"
    try:
        with path.open("rb") as source:
            digest = sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
            data_hash = digest.hexdigest()
    except FileNotFoundError:
        if data_path is not None:
            raise
        data_hash = sha256(df.to_csv(lineterminator="\n").encode("utf-8")).hexdigest()

    hypothesis = candidate_diff
    legacy = isinstance(candidate_diff, Mapping) and isinstance(candidate_diff.get("diff"), Mapping)
    if legacy:
        candidate_diff = candidate_diff["diff"]
    single = isinstance(candidate_diff, Mapping)
    diffs = [candidate_diff] if single else list(candidate_diff)
    if not diffs:
        raise ValueError("At least one hypothesis is required")
    trial_counts = _log_hypotheses(run_dir, data_hash, [hypothesis] if legacy else diffs)
    if isinstance(baseline_spec, Mapping):
        baseline_spec = StrategySpec.from_dict(deepcopy(dict(baseline_spec)))
    specs = [baseline_spec, *(_apply_diff(baseline_spec, diff) for diff in diffs)]
    if "funding_rates" in cost_cfg and any(spec.market != "perp" for spec in specs):
        raise ValueError("funding requires market perp")
    timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.DatetimeIndex(df["timestamp"])
    if timestamps.hasnans or not timestamps.is_monotonic_increasing or timestamps.has_duplicates:
        raise ValueError("Bars must have unique, increasing timestamps")
    gap = max(spec.exit["time_stop"] or 1 for spec in specs)
    edges, test_start = _walk_forward_edges(len(df), gap)
    train_bounds = [(0, int(edges[i]) - gap) for i in range(1, _FOLDS + 1)]
    validation_bounds = [(int(edges[i]), int(edges[i + 1])) for i in range(1, _FOLDS + 1)]
    test_bounds = (test_start, len(df))

    settings = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    limit = _nonnegative(settings["max_dd_worsening"], "max_dd_worsening")
    min_test_trades = settings.setdefault("min_test_trades", _MIN_TEST_TRADES)
    if type(min_test_trades) is not int or min_test_trades <= 0:
        raise ValueError("min_test_trades must be a positive integer")
    config_hash = _digest({"run": dict(cost_cfg), "validation": settings})
    hashes = [_digest(asdict(spec)) for spec in specs]
    ledger = AssumptionsLedger({
        "validator.folds": _FOLDS,
        "validator.purge_gap_bars": gap,
        "validator.purge_gap_without_time_stop_bars": 1,
        "validator.holdout_fraction": 0.20,
        "validator.bootstrap_seed": _BOOTSTRAP_SEED,
        "validator.bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
        "validator.minimum_oos_trades": _MIN_OOS_TRADES,
        "validator.min_test_trades": min_test_trades,
        "validator.confidence": 1 - _ALPHA,
        "validator.max_dd_worsening": limit,
    })

    cache = {}

    def run_slice(index, bounds):
        key = (hashes[index], bounds)
        if key not in cache:
            start, end = bounds
            cache[key] = _run_slice(specs[index], df.iloc[start:end], cost_cfg, capital)
        return cache[key]

    def pair(index, bounds):
        return run_slice(0, bounds), run_slice(index, bounds)

    results = []
    for index, trials in enumerate(trial_counts, start=1):
        folds = [pair(index, bounds) for bounds in validation_bounds]
        diff = np.concatenate([_paired_diff(left[1], right[1]) for left, right in folds])
        if hashes[0] == hashes[index]:
            diff = np.zeros(len(diff))
        interval = _bootstrap_ci(diff)
        drawdown = [_pooled_drawdown(folds, side, capital) for side in (0, 1)]
        splits = {
            "train": [_table(pair(index, bounds), *bounds) for bounds in train_bounds],
            "validation": [_table(fold, *bounds) for fold, bounds in zip(folds, validation_bounds)],
        }
        result = {
            "data_hash": data_hash,
            "baseline_spec_hash": hashes[0],
            "spec_hash": hashes[index],
            "config_hash": config_hash,
            "k": trials,
            "assumptions_ledger": ledger.entries,
            "splits": splits,
            "pooled_oos": {
                "trades": len(diff),
                "diff_mean_net_r": float(diff.mean()) if len(diff) and np.isfinite(diff).all() else None,
                "diff_ci_95": interval,
                "max_drawdown": {"baseline": drawdown[0], "candidate": drawdown[1]},
            },
        }
        results.append((result, diff, interval, drawdown))

    # Freeze every hypothesis's walk-forward results before opening the holdout.
    critic = [{"splits": dict(result["splits"])} for result, *_ in results]
    for index, (result, diff, interval, drawdown) in enumerate(results, start=1):
        test = pair(index, test_bounds)
        result["splits"]["test"] = _table(test, *test_bounds)
        result["verdict"], probability = _verdict(
            diff, interval, drawdown, test, limit, result["k"], min_test_trades
        )
        result["pooled_oos"]["deflated_sharpe_probability"] = probability
        result["gates"] = _acceptance_gates(diff, interval, drawdown, test, limit, min_test_trades, probability)

    reports = [result for result, *_ in results]
    report = reports[0] if single else {"hypotheses": reports}
    with _access_lock(run_dir / ".validation.lock"):
        _write_json(run_dir / "validation.json", report)
        _write_json(run_dir / "validation_critic.json", critic[0] if single else {"hypotheses": critic})
        if legacy:
            comparison = {
                **report,
                "splits": {**report["splits"], "train": report["splits"]["train"][-1],
                           "validation": report["splits"]["validation"][-1]},
            }
            _write_json(run_dir / f"comparison-{report['k']}.json", comparison)
            latest = run_dir / "comparison.json"
            if not latest.exists() or report["k"] > json.loads(latest.read_text(encoding="utf-8"))["k"]:
                _write_json(latest, comparison)
    return report
