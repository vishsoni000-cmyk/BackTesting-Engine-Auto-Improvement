import json
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .spec import AssumptionsLedger
else:
    from spec import AssumptionsLedger


_BOOTSTRAP_SEED = 0
_BOOTSTRAP_RESAMPLES = 1000
_MIN_TRADES = 30


def _finite(value):
    return float(value) if isfinite(value) else None


def _profit_factor(pnl):
    wins = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    if losses:
        return wins / losses
    return np.inf if wins else np.nan


def _interval(samples):
    defined = samples[~np.isnan(samples)]
    if not len(defined):
        return {"lower": None, "upper": None}
    low, high = np.quantile(defined, [0.025, 0.975], method="nearest")
    return {"lower": _finite(low), "upper": _finite(high)}


def _bootstrap(pnl, multiples):
    expectations = np.full(_BOOTSTRAP_RESAMPLES, np.nan)
    expectations_r = np.full(_BOOTSTRAP_RESAMPLES, np.nan)
    factors = np.full(_BOOTSTRAP_RESAMPLES, np.nan)
    if len(pnl):
        rng = np.random.default_rng(_BOOTSTRAP_SEED)
        for i in range(_BOOTSTRAP_RESAMPLES):
            indices = rng.integers(0, len(pnl), size=len(pnl))
            sample = pnl[indices]
            sample_r = multiples[indices]
            sample_r = sample_r[np.isfinite(sample_r)]
            expectations[i] = sample.mean()
            factors[i] = _profit_factor(sample)
            if len(sample_r):
                expectations_r[i] = sample_r.mean()
    return _interval(expectations), _interval(expectations_r), _interval(factors)


def _longest_run(mask):
    longest = current = 0
    for item in mask:
        current = current + 1 if item else 0
        longest = max(longest, current)
    return longest


def _equity_metrics(curve, periods_per_year):
    equity = curve["equity"]
    initial = curve.attrs.get("initial_capital")
    if equity.empty:
        return 0.0, 0, None, None
    values = equity.to_numpy(dtype=float)
    high_water = np.maximum.accumulate(
        values if initial is None else np.r_[initial, values]
    )[-len(values):]
    depth = high_water - values

    index = equity.index
    if index.tz is not None:
        index = index.tz_convert("UTC")
    daily = equity.groupby(index.normalize()).last()
    previous = daily.shift()
    if initial is not None:
        previous.iloc[0] = initial
    returns = (daily / previous - 1).to_numpy(dtype=float)
    returns = returns[np.isfinite(returns)]
    sharpe = sortino = None
    if periods_per_year is not None and len(returns):
        mean = returns.mean()
        downside = sqrt(np.mean(np.minimum(returns, 0) ** 2))
        deviation = returns.std(ddof=1) if len(returns) > 1 else 0
        if deviation:
            sharpe = _finite(sqrt(periods_per_year) * mean / deviation)
        if downside:
            sortino = _finite(sqrt(periods_per_year) * mean / downside)
    return float(depth.max()), _longest_run(depth > 0), sharpe, sortino


def compute_metrics(trades: pd.DataFrame, equity_curve: pd.DataFrame, *, periods_per_year=None) -> dict:
    if periods_per_year is None:
        periods_per_year = equity_curve.attrs.get("periods_per_year")
    if periods_per_year is not None and (type(periods_per_year) is not int or periods_per_year <= 0):
        raise ValueError("periods_per_year must be a positive integer")
    funding_cost = (
        float(trades["funding_cost"].sum())
        if "funding_cost" in trades and equity_curve.attrs.get("funding_modelled") is not False
        else None
    )
    open_trades = []
    if "status" in trades:
        is_open = trades["status"].eq("open").fillna(False)
        open_trades = [
            {"entry_time": trade.entry_time.isoformat(), "unrealised_pnl": float(trade.unrealised_pnl)}
            for trade in trades.loc[is_open].itertuples(index=False)
        ]
        trades = trades.loc[~is_open]

    ledger = equity_curve.attrs.setdefault("assumptions_ledger", AssumptionsLedger())
    ledger.entries.update({
        "metrics.bootstrap_seed": _BOOTSTRAP_SEED,
        "metrics.bootstrap_percentile_method": "nearest",
        "metrics.drawdown_depth_unit": "currency",
        "metrics.undefined_value": None,
    })
    pnl = trades["net_pnl"].to_numpy(dtype=float)
    multiples = trades["r_multiple"].to_numpy(dtype=float, na_value=np.nan)
    defined_r = multiples[np.isfinite(multiples)]
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    n_trades = len(pnl)
    depth, duration, sharpe, sortino = _equity_metrics(equity_curve, periods_per_year)
    expectancy_ci, expectancy_r_ci, profit_factor_ci = _bootstrap(pnl, multiples)
    metrics = {
        "net_pnl": float(pnl.sum()),
        "gross_pnl": float(trades["gross_pnl"].sum()),
        "total_costs": float(sum(items["total"] for items in trades["cost_items"])),
        "fees": float(sum(items.get("fees", 0) for items in trades["cost_items"])),
        "funding_cost": funding_cost,
        "max_drawdown_depth": depth,
        "max_drawdown_duration_bars": duration,
        "sharpe": sharpe,
        "sortino": sortino,
        "profit_factor": _finite(_profit_factor(pnl)),
        "expectancy": float(pnl.mean()) if n_trades else None,
        "expectancy_r": float(defined_r.mean()) if len(defined_r) else None,
        "win_rate": len(wins) / n_trades if n_trades else None,
        "avg_win": float(wins.mean()) if len(wins) else None,
        "avg_loss": float(losses.mean()) if len(losses) else None,
        "longest_losing_streak": _longest_run(pnl < 0),
        "exposure_pct": 100 * float(equity_curve["exposed"].mean()) if len(equity_curve) else None,
        "n_trades": n_trades,
        "expectancy_ci_95": expectancy_ci,
        "expectancy_r_ci_95": expectancy_r_ci,
        "profit_factor_ci_95": profit_factor_ci,
    }
    return {**sample_gate(metrics), "open_trades": open_trades}


def sample_gate(metrics: dict) -> dict:
    if metrics["n_trades"] < _MIN_TRADES:
        return {
            name: {"value": value, "status": "INCONCLUSIVE"} for name, value in metrics.items()
        }
    return metrics


def write_metrics(metrics: dict, path: str | Path = "metrics.json") -> None:
    payload = json.dumps(metrics, sort_keys=True, indent=2, allow_nan=False)
    Path(path).write_text(payload + "\n", encoding="utf-8")
