"""
Validate / calibrate the reconstructed liquidation map against REAL forced
liquidations (Binance `forceOrder` stream collected by ingest/collector.py).

Metric: Spearman rank correlation between modelled liquidated notional per
window and realized liquidated notional per window, separately for longs and
shorts. A map that merely looks plausible scores ~0; a useful one scores
clearly above it. Report these numbers in the write-up.

Binance forceOrder side: SELL = a LONG position was liquidated,
                         BUY  = a SHORT position was liquidated.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .reconstruct import LiquidationMap, LiqParams, PROFILES


def realized_per_bar(liqs: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """liqs: columns ts (ms epoch), side (BUY/SELL), avg_price, filled_qty."""
    if liqs.empty:
        return pd.DataFrame(0.0, index=index, columns=["real_long_usd", "real_short_usd"])
    t = pd.to_datetime(liqs["ts"], unit="ms", utc=True)
    usd = liqs["avg_price"].astype(float) * liqs["filled_qty"].astype(float)
    df = pd.DataFrame({"t": t, "usd": usd, "long": liqs["side"].eq("SELL")})
    step = index[1] - index[0]
    df["bar"] = df["t"].dt.floor(step)
    g = df.groupby(["bar", "long"])["usd"].sum().unstack(fill_value=0.0)
    out = pd.DataFrame(index=index)
    out["real_long_usd"] = g.get(True, pd.Series(dtype=float)).reindex(index).fillna(0.0)
    out["real_short_usd"] = g.get(False, pd.Series(dtype=float)).reindex(index).fillna(0.0)
    return out


def evaluate(bars: pd.DataFrame, liqs: pd.DataFrame, params: LiqParams,
             warmup: int = 864, agg: int = 12, start=None, end=None) -> dict:
    """warmup: bars to discard (pre-existing positions unknown). agg: bars per window."""
    stats, _ = LiquidationMap(params).run(bars)
    real = realized_per_bar(liqs, bars.index)
    df = stats[["wiped_long_usd", "wiped_short_usd"]].join(real).iloc[warmup:]
    if start is not None:
        df = df.loc[df.index >= start]
    if end is not None:
        df = df.loc[df.index < end]
    if df.empty:
        raise ValueError("No covered observations after warm-up")
    windows = df.resample((bars.index[1]-bars.index[0])*agg)
    w = windows.sum().loc[windows.size() == agg]
    out = {"windows": len(w)}
    for side in ("long", "short"):
        a, b = w[f"wiped_{side}_usd"], w[f"real_{side}_usd"]
        rho = spearmanr(a, b).statistic if len(w) > 10 and min(a.nunique(), b.nunique()) > 1 else np.nan
        out[f"rho_{side}"] = rho
    # hit rate: of the top-decile REAL liquidation windows, how many had modelled wipes > 0?
    for side in ("long", "short"):
        b, a = w[f"real_{side}_usd"], w[f"wiped_{side}_usd"]
        if len(b) >= 10 and b.max() > 0:
            top = b.nlargest(int(np.ceil(len(b)*0.1)))
            out[f"hit_top_decile_{side}"] = float((a.loc[top[top > 0].index] > 0).mean())
        else:
            out[f"hit_top_decile_{side}"] = np.nan
    out["score"] = np.nanmean([out["rho_long"], out["rho_short"]])
    return out


def grid_search(bars: pd.DataFrame, liqs: pd.DataFrame, **eval_kw) -> pd.DataFrame:
    """Small grid over leverage profile, side-inference sharpness and MMR."""
    rows = []
    for prof, beta, mmr, w_fund in itertools.product(
            PROFILES, (1.0, 3.0, 6.0), (0.004, 0.005, 0.0075), (0.0, 0.3)):
        p = LiqParams(weights=PROFILES[prof], beta=beta, mmr=mmr, w_fund=w_fund)
        r = evaluate(bars, liqs, p, **eval_kw)
        rows.append(dict(profile=prof, beta=beta, mmr=mmr, w_fund=w_fund, **r))
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
