from collections.abc import Mapping
from functools import reduce
from operator import and_, ge, gt, le, lt, or_

import pandas as pd

if __package__:
    from .spec import StrategySpec, UnsupportedError, _entry_conditions, _validate_operand
else:
    from spec import StrategySpec, UnsupportedError, _entry_conditions, _validate_operand


def sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n).mean()


def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def _wilder(series: pd.Series, n: int) -> pd.Series:
    seed = series.rolling(n).mean()
    ready = seed.notna().cummax()
    observations = series.where(ready.shift(fill_value=False), seed)
    return observations.ewm(alpha=1 / n, adjust=False, ignore_na=True).mean()


def rsi(series: pd.Series, n: int) -> pd.Series:
    change = series.diff()
    gain = _wilder(change.clip(lower=0), n)
    loss = _wilder(-change.clip(upper=0), n)
    return 100 * gain / (gain + loss)


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    previous_close = df["close"].shift()
    true_range = pd.concat(
        [df["high"] - df["low"], (df["high"] - previous_close).abs(),
         (df["low"] - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    return _wilder(true_range, n)


def vwap(df: pd.DataFrame) -> pd.Series:
    index = df.index
    utc_day = (index if index.tz is None else index.tz_convert("UTC")).normalize()
    volume = df["volume"].astype(float)
    typical = (df["high"] + df["low"] + df["close"]) / 3
    total_volume = volume.groupby(utc_day).cumsum()
    return (typical * volume).groupby(utc_day).cumsum() / total_volume.where(total_volume != 0)


def highest(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n).max()


def lowest(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n).min()


def prev(series: pd.Series, n: int) -> pd.Series:
    if type(n) is not int or n < 1:
        raise ValueError("prev.n must be a positive integer")
    return series.shift(n)


_INDICATORS = {
    "sma": sma, "ema": ema, "rsi": rsi, "atr": atr,
    "highest": highest, "lowest": lowest, "prev": prev, "vwap": vwap,
}
_COMPARISONS = {">": gt, "<": lt, ">=": ge, "<=": le}


def indicator_values(df: pd.DataFrame, value: Mapping) -> pd.Series:
    name = value["ind"]
    if name == "vwap":
        return _INDICATORS[name](df)
    source = df if name == "atr" else df[value.get("col", "close")]
    return _INDICATORS[name](source, value["n"])


def evaluate_signals(spec: StrategySpec, df: pd.DataFrame) -> pd.Series:
    conditions = _entry_conditions(spec.entry)
    cache = {}

    def operand(value):
        _validate_operand(value)
        if not isinstance(value, Mapping):
            return pd.Series(value, index=df.index)
        if "ind" not in value:
            return df[value["col"]]
        key = value["ind"], value.get("n"), value.get("col", "close")
        if key not in cache:
            cache[key] = indicator_values(df, value)
        return cache[key]

    def evaluate(condition):
        left = operand(condition["left"])
        right = operand(condition["right"])
        op = condition["op"]
        if op == "cross_above":
            return (left > right) & (left.shift() <= right.shift())
        if op == "cross_below":
            return (left < right) & (left.shift() >= right.shift())
        if op not in _COMPARISONS:
            raise UnsupportedError(f"Unsupported operator {op!r}")
        return _COMPARISONS[op](left, right)

    mode = spec.entry["mode"]
    signals = reduce(and_ if mode == "all" else or_, map(evaluate, conditions))
    return signals.fillna(False).rename("signal")
