"""Historical basis and enough prior funding for the 30-day rolling statistic."""
import asyncio
import time
import aiohttp
import pandas as pd
from .collector import DATA, get_json, _merge_save, backfill_funding

async def prices(session, symbol, endpoint, key):
    end = int(time.time()*1000)
    start = end-32*86400000
    rows = []
    while start < end:
        page = await get_json(session, "/fapi/v1/"+endpoint, **{key:symbol}, interval="5m",startTime=start,limit=1500)
        if not page:
            break
        rows.extend((r[0],float(r[4])) for r in page if r[6]<end)
        start=page[-1][6]+1
    return pd.Series(dict(rows),name=endpoint)

async def main():
    async with aiohttp.ClientSession() as session:
        for symbol in ("BTCUSDT","ETHUSDT"):
            mark=await prices(session,symbol,"markPriceKlines","symbol")
            index=await prices(session,symbol,"indexPriceKlines","pair")
            basis=(mark/index-1).dropna().rename("basis").rename_axis("ts").reset_index()
            _merge_save(basis,DATA/"basis"/f"{symbol}.parquet","ts")
            await backfill_funding(session,symbol,65)
            print(symbol,len(basis),flush=True)

if __name__=="__main__":
    asyncio.run(main())
