"""Verify both markets and all stored feeds through DuckDB and the bar loader."""
from pathlib import Path
import duckdb
import pandas as pd
from .collector import DATA, load_bars


def timeframes(bars, minutes):
    rules = dict(open="first", high="max", low="min", close="last", volume="sum",
                 quote_volume="sum", taker_buy_base="sum", oi="last", funding="last")
    grouped = bars.resample(f"{minutes}min")
    return grouped.agg({k:v for k,v in rules.items() if k in bars}).loc[grouped.size() == minutes//5]


def verify():
    with duckdb.connect() as db:
        for sym in ("BTCUSDT", "ETHUSDT"):
            bars = load_bars(sym)
            assert bars.index.is_monotonic_increasing and bars.index.is_unique
            assert bars.oi.gt(0).all() and bars.low.le(bars.high).all()
            print(sym, "closed bars by timeframe", {m:len(timeframes(bars,m)) for m in (5,15,60,240)})
            for feed in ("depth", "oi_live", "options", "archive"):
                parts = list((DATA/feed/sym).rglob("*.parquet"))
                if not parts:
                    raise RuntimeError(f"Waiting for {sym} {feed}")
                n = db.read_parquet([str(p) for p in parts]).count("*").fetchall()[0][0]
                assert n > 0
                print(sym, feed, n)
            latest = sorted((DATA/"options"/sym).rglob("*.parquet"))[-1]
            chain = pd.read_parquet(latest)
            assert chain.instrument.is_unique and chain.available_at.ge(chain.ts).all()
            assert {"call","put"} == set(chain.kind) and chain.gamma.notna().any()

if __name__ == "__main__":
    verify()
