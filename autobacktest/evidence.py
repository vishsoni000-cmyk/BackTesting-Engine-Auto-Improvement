"""Entry-time features and training evidence for the offline critic."""

import numpy as np
import pandas as pd

from .metrics import _profit_factor, compute_metrics
from .stats.bootstrap import trade_r_intervals


FEATURES = ("volatility", "relative_volume")


def entry_features(bars):
    """Features indexed by fill bar, computed from completed candles only."""
    spread = (bars["high"] - bars["low"]) / bars["close"]
    volume = bars["volume"]
    average_volume = volume.rolling(24).mean().replace(0, np.nan)
    stamps = pd.to_datetime(bars.index, utc=True)
    return pd.DataFrame({
        "hour_of_day": stamps.hour,
        "day_of_week": stamps.day_of_week,
        "volatility": spread.rolling(24).mean().shift(),
        "relative_volume": (volume / average_volume).shift(),
        "regime_flag": (bars["close"] > bars["close"].ewm(span=50, adjust=False).mean()).shift(fill_value=False),
    }, index=bars.index)


def observations(trades, features):
    closed = trades.loc[trades["status"].eq("closed")].set_index("entry_time")
    return closed.join(features)


def mean(series):
    defined = series.dropna()
    return float(defined.mean()) if len(defined) else None


def split_summary(trades, equity):
    metrics = compute_metrics(trades, equity)
    closed = trades.loc[trades["status"].eq("closed")]
    risk = (closed["qty"] * closed["risk_per_unit"]).where(lambda x: x > 0)
    costs = closed["cost_items"].map(lambda items: items["total"])
    intervals = trade_r_intervals(trades)
    pf = _profit_factor(closed["net_pnl"].to_numpy(dtype=float))
    return {
        "fills": len(closed),
        "net_pnl": float(closed["net_pnl"].sum()),
        "profit_factor": "Infinity" if np.isposinf(pf) else (float(pf) if np.isfinite(pf) else None),
        "mean_r": intervals["block"]["mean"],
        "mean_r_ci": intervals,
        "metrics": metrics,
        "r_decomposition": {
            "gross": mean(closed["gross_pnl"] / risk),
            "execution_cost": mean(costs / risk),
            "funding_cost": mean(closed["funding_cost"] / risk),
            "net": mean(closed["r_multiple"]),
        },
    }


def bucket_edges(train):
    return {
        name: train[name].dropna().quantile([1 / 3, 2 / 3]).tolist()
        for name in FEATURES if train[name].notna().any()
    }


def bucket_stats(rows):
    return {
        "fills": len(rows),
        "mean_r": mean(rows["r_multiple"]),
        "net_pnl": float(rows["net_pnl"].sum()),
    }


def breakdowns(rows, edges):
    keys = {
        "hour_of_day": range(24),
        "day_of_week": range(7),
        "side": ("long", "short"),
        "regime_flag": (False, True),
    }
    result = {field: {str(value).lower(): bucket_stats(rows.loc[rows[field].eq(value)]) for value in values}
              for field, values in keys.items()}
    for feature, (first, second) in edges.items():
        values = rows[feature]
        masks = (values <= first, (values > first) & (values <= second), values > second, values.isna())
        result[feature] = {
            bucket: bucket_stats(rows.loc[mask])
            for bucket, mask in zip(("low", "middle", "high", "unavailable"), masks)
        }
    return result


def losing_tree_leaf(train, min_leaf=30):
    """Fit a depth-one squared-error regression tree and return its weaker leaf."""
    winner = None
    best_gain = 0.0
    for feature in FEATURES:
        sample = train[[feature, "r_multiple", "net_pnl"]].dropna().sort_values(feature, kind="stable")
        x, y = sample[feature].to_numpy(), sample["r_multiple"].to_numpy()
        cuts = np.arange(min_leaf, len(y) - min_leaf + 1)
        cuts = cuts[x[cuts - 1] < x[cuts]]
        if not len(cuts):
            continue
        sums = np.cumsum(y)
        left = sums[cuts - 1] / cuts
        right = (sums[-1] - sums[cuts - 1]) / (len(y) - cuts)
        gains = (left - right) ** 2 * cuts * (len(y) - cuts) / len(y)
        index = int(gains.argmax())
        if gains[index] > best_gain:
            best_gain = gains[index]
            cut = cuts[index]
            threshold = float(x[cut - 1] + (x[cut] - x[cut - 1]) / 2)
            weaker = left[index] < right[index]
            winner = {
                "feature": feature,
                "op": "<=" if weaker else ">",
                "threshold": threshold,
                "weak_leaf": bucket_stats(sample.iloc[:cut] if weaker else sample.iloc[cut:]),
                "other_leaf": bucket_stats(sample.iloc[cut:] if weaker else sample.iloc[:cut]),
            }
    return winner
