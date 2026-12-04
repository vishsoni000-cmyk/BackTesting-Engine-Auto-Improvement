"""Public depth and Deribit ticker collection. Run alongside ingest.collector."""
import asyncio
import json
import logging
import time

import aiohttp
import websockets

from .collector import PartBuffer


async def depth(symbols):
    streams = "/".join(s.lower() + "@depth5@500ms" for s in symbols)
    buffers = {s: PartBuffer("depth", s) for s in symbols}
    url = "wss://fstream.binance.com/public/stream?streams=" + streams
    async for socket in websockets.connect(url):
        try:
            async for message in socket:
                event = json.loads(message)["data"]
                buf = buffers[event["s"]]
                bids = sum(float(p) * float(q) for p, q in event["b"])
                asks = sum(float(p) * float(q) for p, q in event["a"])
                buf.add(dict(ts=int(event["E"]), bid_usd=bids, ask_usd=asks,
                             best_bid=max(float(p) for p,q in event["b"]),
                             best_ask=min(float(p) for p,q in event["a"])))
                if len(buf.rows) >= 30:
                    buf.flush()
        except websockets.ConnectionClosed:
            logging.warning("Depth stream disconnected")
        finally:
            for buf in buffers.values():
                buf.flush()


async def result(session, method, **params):
    url = "https://www.deribit.com/api/v2/public/" + method
    for attempt in range(6):
        async with session.get(url, params=params) as response:
            if response.status == 429 or response.status >= 500:
                await asyncio.sleep(float(response.headers.get("Retry-After", 2**attempt)))
                continue
            response.raise_for_status()
            msg = await response.json()
            if "result" in msg:
                return msg["result"]
            if msg.get("error", {}).get("code") != 10028:
                raise RuntimeError(msg.get("error"))
        await asyncio.sleep(2**attempt)
    raise RuntimeError("Deribit request exhausted retries")


async def quotes_for(names):
    quotes = {}
    async with websockets.connect("wss://www.deribit.com/ws/api/v2") as ws:
        await ws.send(json.dumps(dict(jsonrpc="2.0", id=1, method="public/subscribe",
                                      params=dict(channels=[f"ticker.{n}.100ms" for n in names]))))
        async with asyncio.timeout(45):
            while len(quotes) < len(names):
                msg = json.loads(await ws.recv())
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                if msg.get("method") == "subscription":
                    quote = msg["params"]["data"]
                    quotes[quote["instrument_name"]] = quote
    return [quotes[n] for n in names]


async def options(currency):
    symbol = currency + "USDT"
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                chain = await result(session, "get_instruments", currency=currency, kind="option")
                snap = int(time.time() * 1000)
                buf = PartBuffer("options", symbol)
                for i in range(0, len(chain), 100):
                    batch = chain[i:i+100]
                    quotes = await quotes_for([x["instrument_name"] for x in batch])
                    for instrument, quote in zip(batch, quotes):
                        buf.add(dict(snapshot=snap, ts=quote["timestamp"], instrument=instrument["instrument_name"],
                                     strike=instrument["strike"], expiry=instrument["expiration_timestamp"],
                                     kind=instrument["option_type"], oi=quote["open_interest"],
                                     iv=quote["mark_iv"], spot=quote["index_price"], **quote["greeks"]))
                    await asyncio.sleep(0.4)
                # Publish only complete chains. Consumers may use one after available_at.
                available = int(time.time() * 1000)
                for row in buf.rows:
                    row["available_at"] = available
                logging.info("%s saved %d options", symbol, buf.flush())
                await asyncio.sleep(300)
            except (aiohttp.ClientError, OSError, websockets.WebSocketException, TimeoutError, RuntimeError) as exc:
                logging.warning("%s options retry: %s", symbol, exc)
                await asyncio.sleep(30)


async def main():
    await asyncio.gather(depth(["BTCUSDT", "ETHUSDT"]), options("BTC"), options("ETH"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
