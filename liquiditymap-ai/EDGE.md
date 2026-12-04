# Risk and reward experiments

The research journal opens on **2R experiment**. Planned risk/reward, realized average win divided by average loss, net win rate, profit factor, cash P&L and R expectancy are separate columns. A win is a positive trade after fees, slippage, modeled depth impact and actual funding. Profit factor divides total winning USDT by absolute total losing USDT.

## Data and chronological controls

The experiment uses separate BTCUSDT and ETHUSDT USD-M perpetual archives from 2025. Five public first-of-month forced-order samples contain 14,777 normalized exchange observations. June and July set the burst thresholds and fit the detector. August and September select the blend toward base rates, the volume threshold and the density-peak comparison. October 1 is the event holdout. One event holdout day cannot support day-level confidence intervals. Burst frequency and individual level touch outcomes use separate labels.

September 2–30 develops the trade rules. The six specified alternatives are replayed on identical dates starting from 10,000 USDT per portfolio. October is reserved for the development-selected rule. A second study fits a logistic model directly to profitable pullback trades through October 15. October 16–31 selects a probability threshold. November 1–30 evaluates the frozen rule. Every candidate must have enough time for its full outcome window inside its split. Failed validation implies zero authorized research-policy trades. The independently labeled shadow row still shows what entries at the selected threshold would have done.

## What changed

- The liquidation collector writes connection coverage partitions after confirmed connectivity. A disconnect leaves a gap. Live depth now includes best bid and best ask. Earlier intervals cannot be retroactively certified. Archived event counts and notionals reconcile by symbol, side and day in `archive_audit.csv`.
- The calibration grid compares weights of 0, 0.25, 0.5, 0.75 and 1 on the raw detector. The other weight goes to the training-period base rate. The volume rule uses each market's earlier 80th percentile. The equal-count priority comparison ranks a completed test day's alerts retrospectively and serves as a diagnostic.
- The pool audit saves mass-ranked peaks, nearer lower-prominence peaks, distance in ATR, distance-band controls, 15-minute and 120-minute touches, and observed bursts. The lot ledger uses a fixed default leverage profile throughout this comparison to avoid importing November 2026 fitted parameters into a 2025 simulation.
- The trade replay uses the last published depth band strictly before the fill bar. Missing or older-than-two-minute snapshots are flagged by empty depth fields. Added impact scales linearly with actual simulated size divided by quoted band notional. Historical depth bands have no exact bid–ask spread. The fixed market slippage assumption remains a proxy for spread and execution uncertainty. Double-cost scenarios stress both fees and slippage. Filtered variants require depth at the entry decision and compare estimated round-trip costs with initial risk and prior conditional favorable excursion.
- The entry comparison tests repeated and first-per-episode alerts, volume confirmation, a breakout above or below the prior 20-bar range in the direction of the trend, and a failed-squeeze reversal. ATR stops, price targets and a four-hour expiry are fixed. In an ambiguous candle the stop takes precedence. Gaps can exceed planned risk. Portfolios allow one BTC/ETH position at a time.
- The November trade model uses only decision-time derivatives and price features. A retest limit 0.35 ATR inside the setup needs a strict trade-through within three candles. The target solves for an estimated net gain equal to twice the estimated cash loss at a two-ATR stop. Funding, gaps, timeouts and actual execution costs change the realized payout. The model is tested against all filled pullbacks at equal costs.

## Reproduce

From this directory using the project Python environment:

```powershell
.\.venv\Scripts\python.exe -m ingest.edge_history
.\.venv\Scripts\python.exe -m ingest.edge_depth
.\.venv\Scripts\python.exe backtest.py --edge
```

The first two commands cache the public archives. The third runs from disk and refreshes the existing journal. `edge_protocol.json` and `payoff_protocol.json` specify both experiments. Full per-trade data are in `results/backtest/edge/trades.csv` and `payoff_trades.csv`. The October confidence interval uses paired two-day blocks of daily outcomes. The November shadow threshold was selected on validation data and rejected for deployment.

[Binance public data archive](https://github.com/binance/binance-public-data) · [Tardis downloadable archive](https://docs.tardis.dev/downloadable-csv-files)
