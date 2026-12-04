"""
Binance USDT-M futures collector.

  python -m ingest.collector backfill --symbols BTCUSDT ETHUSDT --days 30
  python -m ingest.collector run      --symbols BTCUSDT ETHUSDT

backfill : 5m klines (incl. taker-buy volume), 5m OI history (Binance keeps ~30d),
           funding history.
run      : live `forceOrder` liquidation stream (the one dataset you cannot
           backfill, so start it on day 1) + 60s OI / mark / funding polling.

Storage: Parquet under data/<table>/<symbol>/..., read back with load_*().
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import pandas as pd
import websockets

REST = "https://fapi.binance.com"
WS = "wss://fstream.binance.com/market/stream"
DATA = Path("data")
log = logging.getLogger("collector")

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "_ignore"]


# ---------------------------------------------------------------- storage
def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)                                  # atomic


def _merge_save(new: pd.DataFrame, path: Path, key: str) -> pd.DataFrame:
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new])
    new = new.drop_duplicates(key).sort_values(key).reset_index(drop=True)
    _write(new, path)
    return new


class PartBuffer:
    """Row buffer flushed to date-partitioned Parquet parts."""

    def __init__(self, table: str, symbol: str):
        self.table, self.symbol, self.rows = table, symbol, []

    def add(self, row: dict) -> None:
        self.rows.append(row)

    def flush(self) -> int:
        if not self.rows:
            return 0
        rows = pd.DataFrame(self.rows)
        clock = "available_at" if "available_at" in rows else "ts"
        days = pd.to_datetime(rows[clock], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
        for day, part in rows.groupby(days):
            path = DATA / self.table / self.symbol / f"date={day}" / f"{int(time.time()*1000)}-{uuid.uuid4().hex}.parquet"
            _write(part, path)
        self.rows.clear()
        return len(rows)


# ---------------------------------------------------------------- REST helpers
async def get_json(s: aiohttp.ClientSession, path: str, **params):
    for attempt in range(5):
        async with s.get(REST + path, params=params) as r:
            if r.status == 200:
                return await r.json()
            if r.status in (418, 429):
                wait = int(r.headers.get("Retry-After", 2 ** attempt))
                log.warning("rate limited on %s, sleeping %ss", path, wait)
                await asyncio.sleep(wait)
                continue
            raise RuntimeError(f"{path} -> HTTP {r.status}: {await r.text()}")
    raise RuntimeError(f"{path}: retries exhausted")


async def backfill_klines(s, symbol: str, days: int, interval: str = "5m") -> pd.DataFrame:
    end = int(time.time() * 1000)
    start = end - days * 86_400_000
    out = []
    while start < end:
        k = await get_json(s, "/fapi/v1/klines", symbol=symbol, interval=interval,
                           startTime=start, limit=1500)
        if not k:
            break
        out += k
        start = k[-1][0] + 1
    df = pd.DataFrame(out, columns=KLINE_COLS).drop(columns="_ignore")
    num = [c for c in df.columns if c not in ("open_time", "close_time", "trades")]
    df[num] = df[num].astype(float)
    df = df.loc[df.close_time < end]
    return _merge_save(df, DATA / "klines" / f"{symbol}_{interval}.parquet", "open_time")


async def backfill_oi(s, symbol: str, period: str = "5m") -> pd.DataFrame:
    """openInterestHist only serves the last ~30 days; page backwards."""
    end, out = int(time.time() * 1000), []
    for _ in range(100):
        r = await get_json(s, "/futures/data/openInterestHist", symbol=symbol,
                           period=period, limit=500, endTime=end)
        if not r:
            break
        out += r
        nxt = r[0]["timestamp"] - 1
        if nxt >= end:
            break
        end = nxt
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["oi"] = df["sumOpenInterest"].astype(float)            # base-asset units
    df["oi_usd"] = df["sumOpenInterestValue"].astype(float)
    df = df[["timestamp", "oi", "oi_usd"]]
    return _merge_save(df, DATA / "oi" / f"{symbol}_{period}.parquet", "timestamp")


async def backfill_funding(s, symbol: str, days: int) -> pd.DataFrame:
    start, out = int(time.time() * 1000) - days * 86_400_000, []
    while True:
        r = await get_json(s, "/fapi/v1/fundingRate", symbol=symbol, startTime=start, limit=1000)
        if not r:
            break
        out += r
        start = r[-1]["fundingTime"] + 1
        if len(r) < 1000:
            break
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["funding"] = df["fundingRate"].astype(float)
    return _merge_save(df[["fundingTime", "funding"]], DATA / "funding" / f"{symbol}.parquet", "fundingTime")


# ---------------------------------------------------------------- live
async def liquidation_stream(symbols, bufs: dict[str, PartBuffer], stop: asyncio.Event):
    url = f"{WS}?streams=" + "/".join(f"{s.lower()}@forceOrder" for s in symbols)
    backoff = 1
    while not stop.is_set():
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                log.info("forceOrder stream connected")
                backoff = 1
                covered_since = int(time.time()*1000)
                while not stop.is_set():
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=60)
                    except asyncio.TimeoutError:
                        await asyncio.wait_for(await ws.ping(), timeout=20)
                        msg = None
                    now = int(time.time()*1000)
                    if now-covered_since >= 60_000:
                        for symbol in symbols:
                            coverage = PartBuffer("forceorder_coverage", symbol)
                            coverage.add(dict(ts=now, start_ms=covered_since, end_ms=now))
                            coverage.flush()
                        covered_since = now
                    if msg is None:
                        continue
                    o = json.loads(msg).get("data", {}).get("o")
                    if not o:
                        continue
                    bufs[o["s"]].add(dict(
                        ts=int(o["T"]), symbol=o["s"], side=o["S"],       # SELL = long liquidated
                        price=float(o["p"]), avg_price=float(o["ap"]),
                        orig_qty=float(o["q"]), filled_qty=float(o["z"]), status=o["X"]))
        except Exception as e:                                           # reconnect (24h limit etc.)
            log.warning("ws error: %r, reconnecting in %ss", e, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


async def poll_oi(s, symbols, bufs: dict[str, PartBuffer], stop: asyncio.Event, every: int = 60):
    while not stop.is_set():
        for sym in symbols:
            try:
                oi = await get_json(s, "/fapi/v1/openInterest", symbol=sym)
                pi = await get_json(s, "/fapi/v1/premiumIndex", symbol=sym)
                bufs[sym].add(dict(ts=int(oi["time"]), symbol=sym, oi=float(oi["openInterest"]),
                                   mark=float(pi["markPrice"]), index=float(pi["indexPrice"]),
                                   funding=float(pi["lastFundingRate"])))
            except Exception as e:
                log.warning("poll %s failed: %r", sym, e)
        await asyncio.sleep(every)


async def flusher(all_bufs, stop: asyncio.Event, every: int = 60):
    while not stop.is_set():
        await asyncio.sleep(every)
        n = sum(b.flush() for b in all_bufs)
        if n:
            log.info("flushed %d rows", n)
    for b in all_bufs:
        b.flush()


# ---------------------------------------------------------------- loaders
def load_bars(symbol: str, interval: str = "5m") -> pd.DataFrame:
    """Klines joined with OI history (+ funding forward-filled) -> input for LiquidationMap.run."""
    k = pd.read_parquet(DATA / "klines" / f"{symbol}_{interval}.parquet")
    k.index = pd.to_datetime(k["open_time"], unit="ms", utc=True)
    oi = pd.read_parquet(DATA / "oi" / f"{symbol}_{interval}.parquet")
    # Index bars by open for event bucketing. Each row uses the OI known at close.
    oi.index = pd.to_datetime(oi["timestamp"], unit="ms", utc=True)
    close_times = pd.DatetimeIndex(pd.to_datetime(k["close_time"], unit="ms", utc=True))
    k = k.loc[close_times < pd.Timestamp.now(tz="UTC")].copy()
    close_times = pd.DatetimeIndex(pd.to_datetime(k["close_time"], unit="ms", utc=True))
    k["oi"] = oi["oi"].sort_index().reindex(close_times, method="ffill", tolerance=pd.Timedelta(minutes=5)).to_numpy()
    bars = k.dropna(subset=["oi"]).copy()
    f = DATA / "funding" / f"{symbol}.parquet"
    if f.exists():
        fd = pd.read_parquet(f)
        fd.index = pd.to_datetime(fd["fundingTime"], unit="ms", utc=True)
        bars["funding"] = fd["funding"].reindex(bars.index, method="ffill").fillna(0.0)
    return bars.drop(columns=["open_time", "close_time"])


def load_liquidations(symbol: str) -> pd.DataFrame:
    parts = sorted((DATA / "liquidations" / symbol).glob("date=*/*.parquet"))
    if not parts:
        return pd.DataFrame(columns=["ts", "side", "avg_price", "filled_qty"])
    return pd.concat(map(pd.read_parquet, parts)).drop_duplicates(["ts", "side", "avg_price", "orig_qty"])


# ---------------------------------------------------------------- CLI
async def _backfill(symbols, days):
    async with aiohttp.ClientSession() as s:
        for sym in symbols:
            k = await backfill_klines(s, sym, days)
            o = await backfill_oi(s, sym)
            f = await backfill_funding(s, sym, days)
            log.info("%s: %d klines, %d oi rows, %d funding rows", sym, len(k), len(o), len(f))


async def _run(symbols):
    stop = asyncio.Event()
    liq = {s: PartBuffer("liquidations", s) for s in symbols}
    oi = {s: PartBuffer("oi_live", s) for s in symbols}
    async with aiohttp.ClientSession() as s:
        await asyncio.gather(
            liquidation_stream(symbols, liq, stop),
            poll_oi(s, symbols, oi, stop),
            flusher([*liq.values(), *oi.values()], stop),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["backfill", "run"])
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--days", type=int, default=30)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(_backfill(a.symbols, a.days) if a.mode == "backfill" else _run(a.symbols))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
