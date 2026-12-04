"""
Build the liquidation map from collected data and print the nearest clusters.

  python -m ingest.collector backfill --symbols BTCUSDT --days 30
  python run_map.py --symbol BTCUSDT                 # current map
  python run_map.py --symbol BTCUSDT --validate      # needs collected forceOrder data
  python run_map.py --symbol BTCUSDT --validate --grid
"""
import argparse

import pandas as pd

from ingest.collector import DATA, load_bars
from liqmap.reconstruct import LiquidationMap, LiqParams
from liqmap.validate import evaluate, grid_search

ap = argparse.ArgumentParser()
ap.add_argument("--symbol", default="BTCUSDT")
ap.add_argument("--validate", action="store_true")
ap.add_argument("--grid", action="store_true")
ap.add_argument("--day", default="2026-11-01", help="UTC day with a complete imported liquidation archive")
ap.add_argument("--warmup", type=int, default=864, help="bars to discard (3d of 5m)")
a = ap.parse_args()

pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
bars = load_bars(a.symbol)
m = LiquidationMap(LiqParams())
stats, _ = m.run(bars)
px = bars["close"].iloc[-1]
print(f"{a.symbol} last close {px:,.2f} | live lots {m.n} | modelled OI {stats['live_coins'].iloc[-1]:,.0f}")
print("\nNearest liquidation clusters (mass in USD):")
print(m.clusters(px, bin_width=px * 0.0005).sort_values("price", ascending=False).to_string(index=False))

if a.validate:
    start = pd.Timestamp(a.day, tz="UTC")
    end = start + pd.Timedelta(days=1)
    liqs = pd.read_parquet(DATA / "archive" / a.symbol / f"{a.day}.parquet")
    bars = bars.loc[(bars.index >= start-pd.Timedelta(days=3)) & (bars.index < end)]
    print(f"\nrealized liquidation events collected: {len(liqs)}")
    if a.grid:
        from calibrate import fit
        fit(a.symbol, a.day)
    else:
        print(evaluate(bars, liqs, LiqParams(), warmup=a.warmup,start=start,end=end))
