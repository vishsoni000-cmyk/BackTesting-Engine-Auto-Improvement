import numpy as np
import pandas as pd
import pytest

from liqmap.reconstruct import LiquidationMap, LiqParams
from liqmap.validate import evaluate
from tests.synth import make_bars


def test_liq_price_formulas():
    m = LiquidationMap(LiqParams(mmr=0.005))
    assert m.liq_price(100.0, +1, 10) == pytest.approx(100 * (1 - 0.1 + 0.005))
    assert m.liq_price(100.0, -1, 10) == pytest.approx(100 * (1 + 0.1 - 0.005))
    assert m.liq_price(100.0, +1, 100) == pytest.approx(99.5)   # 100x long: 0.5% below entry


def test_long_lots_below_short_lots_above_entry():
    m = LiquidationMap()
    m._open(1000.0, 100.0, p_long=0.5)
    s = m.state()
    assert (s.loc[s.side > 0, "liq_price"] < 100).all()
    assert (s.loc[s.side < 0, "liq_price"] > 100).all()
    assert s["coins"].sum() == pytest.approx(1000.0)


def test_wipe_when_price_trades_through():
    m = LiquidationMap(LiqParams(drift_tol=10))     # disable OI rescale
    m._open(1000.0, 100.0, p_long=1.0)              # all longs at 100
    before = m.state()["coins"].sum()
    # low=98: 100x (99.5) and 50x (98.5) are wiped (20% of coins); 25x (97.5) and below survive.
    # Liquidations reduce OI, so OI falls by exactly the wiped amount -> no new opens, no closures.
    r = m.step(high=100, low=98.0, vwap=99, oi_prev=1000, oi=800, imb=0, ret_z=0)
    assert r["wiped_long_coins"] == pytest.approx(200.0)
    assert r["wiped_long_coins"] > 0 and r["wiped_short_coins"] == 0
    left = set(m.state()["lev"])
    assert 100 not in left and 50 not in left and {5, 10, 25} <= left
    assert m.state()["coins"].sum() < before


def test_oi_consistency_and_nonnegative():
    bars = make_bars()
    m = LiquidationMap()
    stats, _ = m.run(bars)
    assert (m.size[: m.n] >= 0).all()
    ratio = (stats["live_coins"] / bars["oi"]).iloc[50:]
    assert ratio.between(0.9, 1.1).all()


def test_clusters_sides():
    bars = make_bars(n=900, seed=3)
    m = LiquidationMap()
    m.run(bars)
    px = bars["close"].iloc[-1]
    c = m.clusters(px, bin_width=px * 0.0005)
    assert len(c) > 0
    assert (c.loc[c.side == "long_liq", "dist_pct"] < 0).all()
    assert (c.loc[c.side == "short_liq", "dist_pct"] > 0).all()


def test_validate_runs_and_rewards_matching_liquidations():
    bars = make_bars(n=1500, seed=1)
    stats, _ = LiquidationMap().run(bars)
    rng = np.random.default_rng(0)
    rows = []
    for ts, r in stats.iterrows():          # fake "real" liquidations = noisy copy of modelled wipes
        for side, col in (("SELL", "wiped_long_usd"), ("BUY", "wiped_short_usd")):
            if r[col] > 0:
                rows.append(dict(ts=int(ts.timestamp() * 1000), side=side, avg_price=100.0,
                                 filled_qty=r[col] / 100.0 * rng.lognormal(0, 0.3)))
    res = evaluate(bars, pd.DataFrame(rows), LiqParams(), warmup=100, agg=6)
    assert res["score"] > 0.5
