"""Archive quoted depth bands for pre-fill execution-cost estimates."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from .edge_history import BASE, ROOT, SYMS, cached

def fetch(item):
    sym,date=item
    name=f"{sym}-bookDepth-{date}.zip"
    raw=pd.read_csv(cached(Path("raw")/name,BASE+f"daily/bookDepth/{sym}/{name}"))
    band=raw.percentage.abs().min()
    narrow=raw[raw.percentage.abs()==band]
    book=narrow.pivot_table(index="timestamp",columns="percentage",values="notional",aggfunc="last")
    book=book.rename(columns={-band:"bid_depth",band:"ask_depth"})
    book.index=pd.to_datetime(book.index,utc=True)
    return sym,book.assign(band_bps=100*band)

def main():
    dates=pd.date_range("2025-09-01","2025-11-30").strftime("%Y-%m-%d")
    with ThreadPoolExecutor(6) as ex:
        all_days=list(ex.map(fetch,[(s,d) for s in SYMS for d in dates]))
    for s in SYMS:
        result=pd.concat([book for sym,book in all_days if sym==s]).sort_index()
        result.to_parquet(ROOT/f"{s}_depth.parquet")
        print(s,len(result),flush=True)

if __name__=="__main__":
    main()
