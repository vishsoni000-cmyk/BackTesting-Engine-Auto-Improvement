# LiquidityMap-AI research build

For the strategy backtest and its learned entry filters, [open the finished strategy-lab report](results/strategy_lab/report.html) or follow the [reviewer guide and PowerShell quick start](../README.md).

The [2R experiment](EDGE.md) tests squeeze trading against fixed win-rate, realized payoff and profit-factor objectives. [Open the results journal](results/backtest/journal.html).

## Liquidation and squeeze monitor

Run `.\.venv\Scripts\python.exe squeeze_monitor.py` for one BTC and ETH scan or add `--watch` to refresh every minute. The monitor reads the local market collectors documented below. Results include the exposed side, an estimated liquidation pool, an experimental next-15-minute liquidation-burst probability and the derivatives inputs behind the classification. The complete output is in `results/squeezes/latest.json`. Forecasts are suppressed when the most recent candle is over ten minutes old or an input is missing.

A developing watch combines a preceding hour of OI growth, funding in the crowding direction and a forecast above that market and side's training frequency. A possible squeeze in progress requires price to move at least one prior ATR in the squeeze direction over fifteen minutes, falling OI, at least 1.25 times reference volume and aligned taker flow. The detector also checks recent exchange forced orders on the exposed side. OI counts outstanding contracts and cannot identify the initiating side by itself.

The regularized logistic model learns from timestamped forced order notionals. For each market and side, a burst means the next fifteen-minute notional reaches the first-half training period's 75th percentile among nonempty windows. The estimated pool is a separate output of the reconstructed lot ledger. To reproduce training and the later-half evaluation, run `.\.venv\Scripts\python.exe squeeze_monitor.py --train 2026-11-01`. The held-out scores in `results/squeezes/validation.csv` cover twelve hours of sampled exchange data.

BTCUSDT and ETHUSDT perpetual futures on five- and fifteen-minute execution candles, with hourly and four-hour context. The historical backtest uses the available held-out forecasts. The independent three-layer validation remains pending.

[Open the offline backtest journal](results/backtest/journal.html) or read the [execution rules and results](BACKTEST.md).

## Read the walkthrough

- [Scope, metrics and ingestion examples](BUILD.md)
- [Liquidation map, structure, options and feature examples](RESEARCH.md)
- [Labeling and model validation examples](MODEL.md)
- [Frozen research protocol](protocol.json)
- [Step 8 verification status](results/three_layer_status.json)

## Reproduce the checks

Use Python 3.14 and install requirements.txt in an environment. In this workspace PowerShell can run every command below by replacing python with .\.venv\Scripts\python.exe. Run from this directory. The continuous collectors use public market-data endpoints and require network access. Each continuous command uses a separate terminal.

```powershell
python -m ingest.collector run --symbols BTCUSDT ETHUSDT
python -m ingest.context
python -m ingest.candles
```

For the November 2026 research sample, retain the data directory. The live exchange OI endpoint has limited retention. Re-running a rolling backfill at a later date will produce a different input period. The labels and candidate tables used by this run are stored locally.

```powershell
python -m ingest.collector backfill --symbols BTCUSDT ETHUSDT --days 30
python -m ingest.archive 2026-11-01
python -m ingest.positioning
python -m ingest.inspect_data
python calibrate.py --day 2026-11-01
python features.py
python labels.py
python modeling.py
python -m pytest -q
```

The map grid and holdout JSONs are in results. The classifier experiment writes three purged folds, reliability bins and a plot, matched-control and funding comparisons, ablations, a saved calibrated pair, and held-out predictions. Its separate three-layer evaluation requires contemporaneous wall and pool data in every training, calibration and test partition. Negative and unavailable results have distinct meanings. The status file records the coverage check.

## Data and modeling assumptions

All research timestamps use UTC. The calendar and session detector uses fixed UTC windows. Price crosses are approximated from OHLC candles. Exchange mark-price liquidations, cross margin, variable maintenance tiers and the unknown leverage distribution can differ from the reconstructed ledger. The captured Binance liquidation stream contains sampled forced orders. Deribit OI and gamma are observable while the signed dealer inventory is an assumption. A chain becomes available only after the collector has received all its batches.

H1 and H2 counts describe observations; levels around the same move are dependent. The full model uses both markets and both execution frames. Options and depth observations begin on November 25, 2026. Data gaps remain explicit, and the three-layer comparison must use contemporaneous observations throughout. See MODEL.md for the split logic and joint Brier metric.
