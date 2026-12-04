import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def make_bars():
    """Return reproducible, contiguous UTC candles with independently sampled wicks."""

    def generate(size=300, seed=3103, freq="5min"):
        rng = np.random.default_rng(seed)
        prices = 100 * np.exp(np.r_[0.0, rng.normal(0, 0.012, size)].cumsum())
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=size, freq=freq, tz="UTC"),
                "open": prices[:-1],
                "high": np.maximum(prices[:-1], prices[1:]) * (1 + rng.uniform(0, 0.003, size)),
                "low": np.minimum(prices[:-1], prices[1:]) * (1 - rng.uniform(0, 0.003, size)),
                "close": prices[1:],
                "volume": rng.integers(1, 1000, size),
            }
        )

    return generate


@pytest.fixture
def change_future(make_bars):
    def replace(bars, cut, seed):
        result = bars.copy()
        fields = ["open", "high", "low", "close", "volume"]
        replacement = make_bars(len(bars) - cut, seed)
        for field in fields:
            result.loc[result.index[cut:], field] = replacement[field].to_numpy()
        return result

    return replace
