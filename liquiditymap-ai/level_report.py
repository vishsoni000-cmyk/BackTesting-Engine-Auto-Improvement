"""Explain saved held-out forecasts alongside earlier observed acceptance rates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import P
from ingest.collector import load_bars
from ingest.inspect_data import timeframes


def accepted(closes, level, atr, side):
    """Two consecutive closes beyond the level, then or already on the second
    close at least one ATR outside, all before the first close back inside."""
    consecutive = 0
    for price in closes:
        distance = side * (price - level) / atr
        if distance < 0:
            return False
        consecutive = consecutive + 1 if distance > 0 else 0
        if consecutive >= 2 and distance >= 1:
            return True
    return False


def bucket(frame):
    return frame.assign(side=np.sign(frame.dist), band=np.floor(frame.dist.abs()*2).astype(int))


def report(symbol, minutes):
    root = Path(__file__).resolve().parent
    forecasts = pd.read_parquet(root/"results/predictions.parquet",
                                filters=[("symbol","=",symbol),("minutes","=",minutes)])
    ts = forecasts.ts.max()
    current = bucket(forecasts.loc[forecasts.ts.eq(ts)]).sort_values("dist",key=abs)
    history = pd.read_parquet(root/f"data/labeled/{symbol}_{minutes}.parquet")
    history = bucket(history.loc[(history.label_end < ts) & history.sweep.eq(1)])
    # Count one example per decision time in each distance/type/side cohort.
    keys = ["kind","side","band"]
    history["offset"] = (history.dist.abs()-(history.band+.5)/2).abs()
    history = history.sort_values("offset").drop_duplicates(keys+["ts"])
    bars = timeframes(load_bars(symbol), minutes)
    times = bars.index+pd.Timedelta(minutes=minutes)
    prices = bars.close.to_numpy()
    horizon = P["reversal_horizon_minutes"]//minutes
    lookup = {}
    groups = history.groupby(keys)
    for key in current[keys].drop_duplicates().itertuples(index=False,name=None):
        hits = total = 0
        if key in groups.groups:
            for row in groups.get_group(key).itertuples():
                i = int(row.sweep_bar)
                if i<0 or i+horizon>=len(times) or times[int(row.bar)]!=row.ts:
                    continue
                hits += accepted(prices[i:i+horizon+1],row.level,row.atr,row.side)
                total += 1
        lookup[key] = f"{100*hits/total:.1f}% ({hits}/{total})" if total else "No history"
    print(f"{symbol} | {minutes}m | saved forecast {ts.tz_convert('Asia/Kolkata'):%Y-%m-%d %H:%M} IST | close {current.close.iloc[0]:,.2f} USDT")
    rows = []
    for r in current.itertuples():
        rows.append({"Level (USDT)":f"{r.level:,.2f}", "Side":"Above" if r.side>0 else "Below",
                     "Source":r.kind.replace("_"," "), "Sweep in 2h":f"{r.p_sweep:.1%}",
                     "Reverse if swept":f"{r.p_reverse:.1%}",
                     "Acceptance in past sweeps":lookup[r.kind,r.side,r.band]})
    print(pd.DataFrame(rows).to_string(index=False))
    print("Acceptance counts earlier swept levels of the same type, side and half-ATR distance band.")
    print("Rule: two consecutive closes beyond the level and a close at least 1 ATR beyond it on or after the second, before any close back inside, within 2h of the sweep.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol",choices=P["symbols"],default="BTCUSDT")
    parser.add_argument("--minutes",type=int,choices=P["execution_minutes"],default=5)
    args = parser.parse_args()
    report(args.symbol,args.minutes)
