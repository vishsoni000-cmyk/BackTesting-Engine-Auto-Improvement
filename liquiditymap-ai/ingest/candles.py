"""Roll completed candles and funding history forward with idempotent REST pages."""
import asyncio
import logging
import aiohttp
from .collector import backfill_klines, backfill_funding, backfill_oi

async def main():
    async with aiohttp.ClientSession() as session:
        while True:
            for symbol in ("BTCUSDT", "ETHUSDT"):
                try:
                    await backfill_klines(session,symbol,1)
                    await backfill_funding(session,symbol,35)
                    await backfill_oi(session,symbol)
                except (aiohttp.ClientError, RuntimeError, TimeoutError):
                    logging.exception("Could not refresh %s",symbol)
            await asyncio.sleep(300)

if __name__ == "__main__":
    asyncio.run(main())
