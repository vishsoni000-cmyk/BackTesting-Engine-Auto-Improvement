"""Robustness checks for completed backtests."""

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from itertools import islice
from math import fsum
from numbers import Real
from pathlib import Path

import numpy as np

if __package__:
    from .engine import run_backtest
    from .metrics import compute_metrics
    from .spec import AssumptionsLedger
    from .stats.bootstrap import trade_r_intervals
else:
    from engine import run_backtest
    from metrics import compute_metrics
    from spec import AssumptionsLedger
    from stats.bootstrap import trade_r_intervals


def monte_carlo(trades, *, seed=None):
    """Return currency drawdown and final net P&L percentiles for closed trades."""
    if seed is None:
        seed = 0
        ledger = trades.attrs.setdefault("assumptions_ledger", AssumptionsLedger())
        ledger.entries["robustness.monte_carlo_seed"] = seed
    pnl = trades.loc[trades["status"] == "closed", "net_pnl"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    equity = np.zeros(len(pnl) + 1)
    drawdowns = np.empty(1000)
    for trial in range(len(drawdowns)):
        np.cumsum(rng.permutation(pnl), out=equity[1:])
        drawdowns[trial] = np.max(np.maximum.accumulate(equity) - equity)
    percentiles = (5, 50, 95)
    labels = [f"p{value}" for value in percentiles]
    # Every permutation contains the same closed trades and has the same final P&L.
    return {
        "max_drawdown": dict(zip(labels, np.percentile(drawdowns, percentiles).tolist())),
        "final_pnl": dict.fromkeys(labels, fsum(pnl)),
    }


def _metrics_delta(baseline, stressed):
    deltas = {}
    for key, before in baseline.items():
        if key == "open_trades":
            continue
        after = stressed[key]
        if isinstance(before, Mapping) and "value" in before:
            before = before["value"]
        if isinstance(after, Mapping) and "value" in after:
            after = after["value"]
        if isinstance(before, Mapping):
            deltas[key] = {
                bound: after[bound] - value if value is not None and after[bound] is not None else None
                for bound, value in before.items()
            }
        else:
            deltas[key] = after - before if before is not None and after is not None else None
    return deltas


def cost_stress(spec, df, cost_config, *, initial_capital, baseline_metrics=None):
    """Return stressed minus baseline metric values after doubling configured slippage."""
    if baseline_metrics is None:
        baseline_metrics = compute_metrics(*run_backtest(spec, df, cost_config, initial_capital=initial_capital))
    trades, equity = run_backtest(spec, df, stress_config(cost_config), initial_capital=initial_capital)
    stressed = compute_metrics(trades, equity)
    return {**_metrics_delta(baseline_metrics, stressed), "mean_r": trade_r_intervals(trades)}


def stress_config(cost_config):
    return dict(cost_config, slippage_value=2 * cost_config["slippage_value"])


def _numeric_params(value, path):
    if isinstance(value, Real) and not isinstance(value, bool):
        yield path, value
        return
    if isinstance(value, Mapping):
        children = value.items()
    elif isinstance(value, (list, tuple)):
        children = enumerate(value)
    elif is_dataclass(value):
        children = ((field.name, getattr(value, field.name)) for field in fields(value))
    else:
        return
    for key, child in children:
        yield from _numeric_params(child, (*path, key))


def _replace_param(value, path, replacement):
    if not path:
        return replacement
    key, *rest = path
    if isinstance(value, Mapping):
        return {**value, key: _replace_param(value[key], rest, replacement)}
    if isinstance(value, (list, tuple)):
        updated = list(value)
        updated[key] = _replace_param(value[key], rest, replacement)
        return tuple(updated) if isinstance(value, tuple) else updated
    return replace(value, **{key: _replace_param(getattr(value, key), rest, replacement)})


def _pnl_metrics(trades):
    pnl = trades.loc[trades["status"] == "closed", "net_pnl"]
    net_pnl = fsum(pnl)
    return {"net_pnl": net_pnl, "expectancy": net_pnl / len(pnl) if len(pnl) else None}


def sensitivity(spec, df, cost_config, *, initial_capital, baseline_trades=None):
    """Rerun the first four numeric entry, exit, or sizing parameters one at a time."""
    if baseline_trades is None:
        baseline_trades, _ = run_backtest(spec, df, cost_config, initial_capital=initial_capital)
    baseline = _pnl_metrics(baseline_trades)
    params = (param for section in ("entry", "exit", "sizing")
              for param in _numeric_params(getattr(spec, section), (section,)))
    results = {}
    for path, value in islice(params, 4):
        name = "".join(f"[{key}]" if isinstance(key, int) else f".{key}" for key in path)[1:]
        levels = {}
        for label, factor in (("-20%", 0.8), ("0%", 1), ("+20%", 1.2)):
            changed = value * factor
            if path[-1] in {"n", "time_stop"}:
                changed = round(changed)
            if path[0] == "exit" and path[-1] == "value":
                distance = spec.exit[path[1]]
                if distance["unit"] == "pct" and not 0 < changed < 1:
                    levels[label] = {"value": changed, "net_pnl": None, "expectancy": None}
                    continue
            metrics = baseline
            if changed != value:
                variant = _replace_param(spec, path, changed)
                trades, _ = run_backtest(variant, df, cost_config, initial_capital=initial_capital)
                metrics = _pnl_metrics(trades)
            levels[label] = {"value": changed, **metrics}
        pnls = [level["net_pnl"] for level in levels.values() if level["net_pnl"] is not None]
        start = baseline["net_pnl"]
        fragile = min(pnls) < 0 < max(pnls) or start - min(pnls) > 0.5 * abs(start)
        results[name] = {"levels": levels, "flag": "FRAGILE" if fragile else None}
    return results


def run_robustness(spec, df, cost_config, *, initial_capital, path="robustness.json", seed=None):
    """Run all three checks and write their results to robustness.json by default."""
    trades, equity = run_backtest(spec, df, cost_config, initial_capital=initial_capital)
    ledger = equity.attrs["assumptions_ledger"]
    if "assumptions_ledger" in df.attrs:
        ledger.entries.update(df.attrs["assumptions_ledger"].entries)
    trades.attrs["assumptions_ledger"] = ledger
    results = {
        "monte_carlo": monte_carlo(trades, seed=seed),
        "cost_stress": cost_stress(spec, df, cost_config, initial_capital=initial_capital,
                                   baseline_metrics=compute_metrics(trades, equity)),
        "sensitivity": sensitivity(spec, df, cost_config, initial_capital=initial_capital,
                                   baseline_trades=trades),
        "assumptions": ledger.entries,
    }
    Path(path).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return results
