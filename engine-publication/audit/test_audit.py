"""Independent release checks for clock integrity, execution and accounting."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from autobacktest.engine import BacktestEngine
from autobacktest.metrics import performance_metrics
from autobacktest.ohlcv import fetch_ohlcv, validate_ohlcv
from autobacktest.validation import walk_forward_splits
from run import reference_equity


def test_exchange_milliseconds_preserve_session():
    class Exchange:
        def fetch_ohlcv(self,*args,**kwargs):
            return [[1704067200000,100,101,99,100,5]]
    actual=fetch_ohlcv(Exchange()).timestamp.iloc[0]
    assert actual==pd.Timestamp("2024-01-01",tz="UTC")


def test_reject_missing_timestamp():
    bars=pd.DataFrame([[None,100,101,99,100,5]],columns="timestamp open high low close volume".split())
    with pytest.raises(ValueError):
        validate_ohlcv(bars)


def test_walk_forward_rejects_future_training():
    times=pd.to_datetime(["2025-03-01","2025-01-01","2025-02-01"],utc=True)
    data=pd.DataFrame({"timestamp":times})
    try:
        folds=list(walk_forward_splits(data,1,1))
    except ValueError:
        return
    assert all(f.train.timestamp.max()<f.test.timestamp.min() for f in folds)


def test_flat_volatility_matches_corrected_contract():
    metrics=performance_metrics(pd.DataFrame({"equity":[100,100,100]}))
    assert metrics["annualized_volatility_pct"]==0 and metrics["sharpe_ratio"] is None


@pytest.mark.parametrize("seed",range(20))
def test_randomized_accounting(seed):
    rng=np.random.default_rng(seed)
    opens=np.exp(rng.normal(0,0.03,128).cumsum())*100
    closes=opens*np.exp(rng.normal(0,0.02,128))
    data=pd.DataFrame(dict(timestamp=pd.date_range("2025-01-01",periods=128,freq="h",tz="UTC"),
        open=opens,close=closes,high=np.maximum(opens,closes),low=np.minimum(opens,closes),volume=10))
    targets=rng.integers(0,2,len(data))
    fee,slip=rng.uniform(0,.01,2)
    class Fixed:
        def generate_signals(self,data):
            return pd.Series(targets[:len(data)], index=data.index)
    result=BacktestEngine(diagnostic=True, fee_rate=fee,slippage_rate=slip).run(data,Fixed())
    equity,changes=reference_equity(data,targets,fee,slip)
    np.testing.assert_allclose(result.equity_curve.equity,equity)
    np.testing.assert_array_equal(result.trades.timestamp,data.timestamp[changes!=0])
