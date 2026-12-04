# Backtesting engine audit

Audited Git commit `57614d1b244d3db76434640ffc996387b93bb417`. All 45 upstream tests passed on the original code. Twenty independent randomized accounting tests also passed. Four other probes exposed three data/validation defects and a documentation discrepancy.

| Check | Original observation | Local correction |
|---|---|---|
| Exchange ingestion | CCXT millisecond 1704067200000 became 1970-01-01 00:28:24.067200 UTC instead of 2024-01-01 midnight. Intraday session boundaries become invalid. | Set the unit in the CCXT adapter. |
| Missing time | A null candle timestamp passed validation. | Reject missing timestamps. |
| Walk-forward ordering | Rows ordered March, January, February put March in training before a January test. | Reject missing, unordered or duplicate times when a timestamp column or datetime index exists. Undated frames retain positional splitting. |
| Flat equity | The docstring promised undefined volatility. The calculation returned zero. | Document zero volatility and undefined Sharpe, and verify both. |

After local corrections, 69 tests passed. No change was needed to the trading or equity arithmetic.

## Market replay

The historical audit ran against the original execution code using 20,544 completed 15-minute candles per symbol. Each Binance spot monthly ZIP was verified against its published SHA-256 checksum. The loader verifies a complete regular UTC grid from May through November 2025. Raw archive times are explicitly converted from microseconds. The exchange-adapter defect therefore did not affect the strategy results.

- Mean reversion enters long after a close below the 20-bar mean minus two population standard deviations. It exits on a close at or above the mean.
- VWAP reclaim enters on a cross above the current UTC day's cumulative typical-price VWAP and exits on a close at or below it. The first bar of each new UTC day sets the target flat, effective at the next open. This is a bar-based approximation of trade-level VWAP.
- The benchmark buys at the second candle open and holds. Each strategy and symbol starts separately with 10,000 quote units. Trades use the entire available balance.
- Base costs are 10 basis points of fees and 5 basis points of adverse slippage per side. Stress runs use zero or double those costs. Open positions are marked at the final close. Win rates and profit factors use completed round trips only. November return uses the existing portfolio value immediately before November.
- Each of 18 historical replays was compared with independently constructed signal targets and a compounded return series. Checks cover each bar's equity, all fill times, sides, prices and fees, total return, drawdown, volatility and Sharpe. Prefix checks verify that truncating future candles preserves prior signals for these strategies.
- One historical window and deterministic fills cannot validate real fill quality, capacity, short selling, futures funding, or an arbitrary third-party strategy's handling of future information.

## Repeat locally

From the engine-audit folder in PowerShell, using the shared project environment:

```powershell
$python = '..\liquiditymap-ai\.venv\Scripts\python.exe'
& $python -m pytest tests audit/test_audit.py -q
& $python audit/get_history.py
& $python audit/run.py
```

Existing downloads can be reused offline by running the last command directly. Full-precision results for all cost scenarios and the base-cost fill logs are under `audit/results/`.
