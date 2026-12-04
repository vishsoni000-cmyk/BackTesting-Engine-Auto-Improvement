"""Import a complete public Tardis Binance Futures daily liquidation file."""
import argparse
import io
import urllib.request
import pandas as pd
from .collector import DATA, _write

def fetch(day, symbol):
    stamp = pd.Timestamp(day, tz="UTC")
    url = f"https://datasets.tardis.dev/v1/binance-futures/liquidations/{stamp:%Y/%m/%d}/{symbol}.csv.gz"
    with urllib.request.urlopen(url, timeout=90) as response:
        raw = pd.read_csv(io.BytesIO(response.read()), compression="gzip")
    assert raw.symbol.eq(symbol).all() and raw.exchange.eq("binance-futures").all()
    assert raw.side.isin(["buy", "sell"]).all()
    out = pd.DataFrame(dict(ts=raw.timestamp // 1000, side=raw.side.str.upper(),
                            avg_price=raw.price, filled_qty=raw.amount))
    assert out.ts.between(stamp.value//10**6, (stamp + pd.Timedelta(days=1)).value//10**6-1).all()
    _write(out, DATA / "archive" / symbol / f"{stamp:%Y-%m-%d}.parquet")
    print(symbol, day, len(out), "archived observations")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day")
    args = parser.parse_args()
    for sym in ("BTCUSDT", "ETHUSDT"):
        fetch(args.day, sym)
