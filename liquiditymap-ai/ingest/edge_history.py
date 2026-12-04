"""Isolated historical panel for the locked squeeze experiment. Public sources only."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import time
import urllib.request
import zipfile
import pandas as pd

ROOT=Path("data/edge_history")
BASE="https://data.binance.vision/data/futures/um/"
PROTOCOL=json.loads(Path("edge_protocol.json").read_text())
SYMS=("BTCUSDT","ETHUSDT")

def read_url(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=60) as r:
                return r.read()
        except OSError:
            if attempt==2:
                raise
            time.sleep(2**attempt)

def cached(path,url):
    dst=ROOT/path
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(".part")
    tmp.write_bytes(read_url(url))
    tmp.replace(dst)
    return dst

def frame(sym,category,period):
    monthly=category!="metrics"
    folder="monthly" if monthly else "daily"
    token="5m" if category=="klines" else category
    extra="5m/" if category=="klines" else ""
    file=f"{sym}-{token}-{period}.zip"
    url=f"{BASE}{folder}/{category}/{sym}/{extra}{file}"
    p=cached(Path("raw")/file,url)
    with zipfile.ZipFile(p) as z:
        return pd.read_csv(z.open(z.namelist()[0]))

def prepare(sym):
    dates=sorted({d for a in PROTOCOL["event_fit_days"]+PROTOCOL["event_calibration_days"]+PROTOCOL["event_test_days"]
                  for d in pd.date_range(pd.Timestamp(a)-pd.Timedelta(days=3),a)} |
                 set(pd.date_range("2025-08-29","2025-11-30")))
    months=sorted({d.strftime("%Y-%m") for d in dates})
    bars=pd.concat([frame(sym,"klines",m) for m in months]).drop_duplicates("open_time").sort_values("open_time")
    bars=bars.rename(columns={"taker_buy_volume":"taker_buy_base","taker_buy_base_volume":"taker_buy_base"})
    bars.index=pd.to_datetime(bars.open_time,unit="ms",utc=True)
    with ThreadPoolExecutor(5) as ex:
        oi=pd.concat(list(ex.map(lambda d:frame(sym,"metrics",d.strftime("%Y-%m-%d")),dates)))
    oi.index=pd.to_datetime(oi.create_time,utc=True)
    oi=oi.sort_index().loc[lambda t:~t.index.duplicated(keep="last")]
    bars["oi"]=oi.sum_open_interest.reindex(bars.index,method="ffill",tolerance=pd.Timedelta(minutes=5)).to_numpy()
    funding=pd.concat([frame(sym,"fundingRate",m) for m in months]).sort_values("calc_time")
    funding.index=pd.to_datetime(funding.calc_time,unit="ms",utc=True)
    bars["funding"]=funding.last_funding_rate.reindex(bars.index,method="ffill",tolerance=pd.Timedelta(hours=12)).to_numpy()
    bars[["open","high","low","close","volume","quote_volume","taker_buy_base","oi","funding"]].to_parquet(ROOT/f"{sym}.parquet")
    funding.last_funding_rate.rename("funding").to_frame().to_parquet(ROOT/f"{sym}_funding.parquet")
    for date in PROTOCOL["event_fit_days"]+PROTOCOL["event_calibration_days"]+PROTOCOL["event_test_days"]:
        day=pd.Timestamp(date,tz="UTC")
        url=f"https://datasets.tardis.dev/v1/binance-futures/liquidations/{day:%Y/%m/%d}/{sym}.csv.gz"
        raw=pd.read_csv(cached(Path("raw")/f"{sym}-liq-{date}.csv.gz",url))
        assert raw.symbol.eq(sym).all() and raw.exchange.eq("binance-futures").all() and raw.side.isin(["sell","buy"]).all()
        assert pd.to_datetime(raw.timestamp,unit="us",utc=True).dt.floor("D").eq(day).all()
        raw.to_parquet(ROOT/f"{sym}_events_{date}.parquet",index=False)
    print(sym,"ready",int(bars.oi.notna().sum()),flush=True)

if __name__=="__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(prepare,SYMS))
