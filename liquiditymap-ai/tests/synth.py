"""Synthetic bars so the map can be tested offline."""
import numpy as np
import pandas as pd


def make_bars(n=1500, seed=0, start_price=60_000.0, freq="5min"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq=freq, tz="UTC")
    ret = rng.normal(0, 0.0015, n)
    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.r_[start_price, close[:-1]]
    spread = np.abs(rng.normal(0, 0.0012, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = rng.uniform(200, 800, n)
    buy_share = np.clip(0.5 + 8 * ret + rng.normal(0, 0.05, n), 0.05, 0.95)
    oi = 90_000 + np.cumsum(rng.normal(0, 60, n) + 40 * np.abs(ret) / 0.0015)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": vol, "taker_buy_base": vol * buy_share, "oi": oi,
                         "funding": 0.0001}, index=idx)
