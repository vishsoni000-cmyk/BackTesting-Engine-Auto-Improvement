"""Fit on the first half of an archived UTC day; score the untouched second half."""
import argparse
from pathlib import Path
import pandas as pd
from ingest.collector import DATA, load_bars
from liqmap.reconstruct import LiqParams, PROFILES
from liqmap.validate import evaluate, grid_search

def fit(symbol, day):
    start = pd.Timestamp(day,tz="UTC")
    split = start + pd.Timedelta(hours=12)
    end = start + pd.Timedelta(days=1)
    events = pd.read_parquet(DATA/"archive"/symbol/f"{day}.parquet")
    bars = load_bars(symbol)
    bars = bars.loc[(bars.index >= start-pd.Timedelta(days=3)) & (bars.index < end)]
    if len(bars) != 4*288 or bars.index.to_series().diff().dropna().ne(pd.Timedelta(minutes=5)).any():
        raise ValueError("Calibration requires four contiguous days of complete bars")
    grid = grid_search(bars.loc[bars.index < split],events,start=start,end=split)
    if grid.score.isna().all():
        raise ValueError("No identifiable calibration score")
    best = grid.iloc[0]
    params = LiqParams(weights=PROFILES[best.profile],beta=best.beta,mmr=best.mmr,w_fund=best.w_fund)
    metrics = evaluate(bars,events,params,start=split,end=end)
    out = Path("results")
    out.mkdir(exist_ok=True)
    grid.to_csv(out/f"{symbol}_grid.csv",index=False)
    report = dict(day=day, symbol=symbol, observations=len(events), fit_end=split.isoformat(),
                  profile=best.profile,beta=best.beta,mmr=best.mmr,w_fund=best.w_fund,**metrics)
    pd.Series(report).to_json(out/f"{symbol}_map.json",indent=2)
    print(report,flush=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--day",default="2026-11-01")
    args=parser.parse_args()
    for symbol in ("BTCUSDT","ETHUSDT"):
        fit(symbol,args.day)
