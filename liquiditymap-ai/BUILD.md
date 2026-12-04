# LiquidityMap-AI build and verification

Run commands from the directory containing this file with the project Python environment active.

## 1. Freeze the research question

`protocol.json` records the markets, horizons, feature cutoffs, and success metrics before fitting. Its H1 control uses levels in the same distance bin on a different matched occasion. At a fixed price, an exact match on both side and distance would reproduce the original level. H2 compares reversal rates among already-swept levels. H3 compares probability errors on identical held-out candidates so differences in sample difficulty cannot explain the result.

Example: a BTC candidate seen at 10:00 UTC can be swept through 12:00 UTC. A two-hour horizon covers 24 five-minute closes or eight fifteen-minute closes. The subsequent reversal window can extend to 14:00 UTC. The two-hour horizons, thresholds and 0.5% risk fraction are implementation choices. The collector starts from `python -m ingest.collector run --symbols BTCUSDT ETHUSDT`.

## 2. Collect time-aligned observations

The Binance collector pages through candles, open interest and funding and stores them in Parquet. Live polling captures mark, index and OI. The WebSocket buffers forced orders. A sell liquidation represents a forced long exit. The separate context collector subscribes to five-level depth snapshots and obtains a full Deribit ticker chain for each currency. Each ticker has its own observation time. The chain becomes eligible only after the last request completes.

Example: bids of 100 units at 50 and asks of 80 units at 51 give bid depth of 5,000 and ask depth of 4,080 in quote currency. A consumer can calculate imbalance as (5,000 − 4,080) / (5,000 + 4,080) = 0.1013. If an options chain finishes at 10:04, a 10:00 decision cannot use it.

Run `python -m ingest.collector backfill --symbols BTCUSDT ETHUSDT --days 30`, `python -m ingest.context`, and `python -m ingest.inspect_data`. The verifier queries stored partitions with DuckDB, checks option identity and availability, and builds 15-minute, hourly and four-hour contexts from complete five-minute bars. Run `python -m ingest.archive 2026-11-01` to reproduce the historical event sample from Tardis. Archived rows are normalized exchange observations. The exchange stream is sampled and does not capture every forced trade.
