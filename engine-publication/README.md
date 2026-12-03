# BackTesting-Engine

The project is built as a sequence of working modules, starting with the backtesting engine and adding analytics, validation, and AI.

A research-focused cryptocurrency backtesting engine built incrementally around data integrity, realistic execution assumptions, reproducible evaluation, and evidence-based error learning.

## Current implementation

- **OHLCV ingestion:** CSV loading and CCXT-compatible fetch adapter.
- **Candle validation:** UTC timestamps, sorted/unique candles, finite positive prices, non-negative volume, and consistent high/low ranges.
- **Strategy interface:** deterministic target-position signals; EMA crossover baseline (spot long/flat).
- **Execution simulator:** signal from candle close fills at the next candle open; adverse slippage and fees are applied to buys and sells.
- **Accounting:** cash, quantity, marked-to-market equity curve, and fill ledger.
- **Performance metrics:** total return, maximum drawdown, annualized volatility, and Sharpe ratio.
- **Walk-forward splits:** expanding chronological train/test folds with no shuffling.
- **Error memory:** stable fingerprints, repeat counts, persisted diagnostics, and confirmed resolution notes. Backtest errors can be recorded by passing an error-memory instance to the engine.

The local Streamlit interface imports strategy files, translates supported trading prompts, and generates an interactive performance journal. Its rule-based critic summarizes observed outcomes, flags small samples, and suggests checks. For supported above/below entries, a fixed experiment compares the baseline with a fresh crossover on three chronological development folds at three cost levels. It records each trial in SQLite and returns Reject or Inconclusive.

After installing the project, start the interface with `python -m streamlit run import_app.py`. Upload your own candle history or download the sample 15-minute history with `python audit/get_history.py`. For five-minute examples run `python -c "from audit.get_history import download; download(5)"`.

## Setup

### Visual research journal

Normal engine runs require six uninterrupted calendar months of equally spaced
UTC crypto candles, daily or finer. The final candle contributes its duration.
Each full result includes trade, equity, calendar, risk and critic data in
`result.journal`. Use `BacktestEngine(diagnostic=True)` for small execution
fixtures. Diagnostic results cannot be published as research journals.

```python
from autobacktest.journal import write_journal

result = BacktestEngine().run(data, strategy)
write_journal("strategy-report.html", [("BTCUSDT", result)])
```

Pass multiple independent runs to compare symbols and strategies. Strategies
may supply `entry_plan(previous_candle, fill_price)` returning a dictionary
with stop, target and tag. These describe the original plan for reporting.
The signal strategy remains responsible for exits. Without a recorded initial
stop the journal reports zero R coverage. For the audited BTC/ETH examples,
run `python audit/run.py` after downloading the archive with
`python audit/get_history.py`. Open `audit/results/journal.html` locally.

Install uv 0.11.8, then run these commands from the checkout. The lockfile pins the dependencies and uv installs this checkout in editable mode in the local `.venv`.

```bash
uv sync --locked --extra dev --python 3.12
uv run --no-sync python -m pytest tests audit/test_audit.py --cov=autobacktest.engine --cov-fail-under=85
uv run --no-sync streamlit run import_app.py
```

On Windows, double-click `Open Strategy Import.cmd` to sync the locked runtime and launch on port 8537. Each new research journal captures the installed engine version and Git commit at analysis time. Tracked edits are marked as local changes. Installations without a checkout report an unavailable Git revision.

## Quick start

Prepare a CSV with these required columns:

`timestamp, open, high, low, close, volume`

Then run a baseline backtest:

```python
from autobacktest.engine import BacktestEngine
from autobacktest.metrics import performance_metrics
from autobacktest.ohlcv import load_ohlcv_csv
from autobacktest.strategies import EMACrossover

data = load_ohlcv_csv("data/BTC_USDT_1h.csv")
strategy = EMACrossover(fast_period=12, slow_period=26)

result = BacktestEngine(
    initial_cash=10_000,
    fee_rate=0.001,
    slippage_rate=0.0005,
).run(data, strategy)

metrics = performance_metrics(
    result.equity_curve,
    periods_per_year=365 * 24,  # hourly candles
)
print(metrics)
print(result.trades)
```

To persist recurring failures:

```python
from autobacktest.error_memory import ErrorMemory

memory = ErrorMemory("data/error_memory.json")
engine = BacktestEngine(error_memory=memory)
```

## Execution assumptions and limitations

- The spot engine targets either cash or a fully invested long position. Structural replay supports synthetic longs and shorts.
- Pass `execution=ExecutionConfig(participation=0.05)` to `BacktestEngine` or structural `replay`. Import `ExecutionConfig` from `autobacktest.execution`. The cap defaults to 10% of each execution bar's observed base volume and accepts 5% through 10%. All fills in that bar share its capacity. Spot buys carry the unspent cash budget, and sells carry the outstanding inventory until the target changes. Structural limit remainders require another trade-through while active. Triggered stops carry as market orders.
- Market and stop fills pay taker fees. Resting limits, including structural profit targets, pay maker fees and retain their matched price. Taker slippage as a fraction of the reference price equals `spread_bps/20000 + range_fraction * previous_range/previous_close + impact_bps/10000 * sqrt(fill_quantity/ADV)`. ADV averages base volume over complete preceding UTC days in the trailing window (default 20). Taker fills requiring ADV wait for a positive observation. Observed bar volume models available liquidity across a bar, so an open-priced fill represents an execution approximation.
- For fixed slippage with capped fills, use `ExecutionConfig(model="fixed", fixed_bps=5)`. Calls without an execution configuration retain legacy fixed costs and uncapped sizing. The journal records the configuration, fees by liquidity role, and slippage already included in fill prices.
- Signals calculated from candle close are executed no earlier than the next candle open.
- Buy slippage increases the fill price; sell slippage decreases it.
- Spot holdings are marked at the final close. Structural replay attempts liquidation using remaining final-bar capacity and marks residual inventory at the close.
- The crossover comparison replays fixed rules on complete development windows. The separate final_exam() interface logs holdout access.
- Metrics depend on the correct bar frequency supplied through `periods_per_year`.

## Error-learning design

Errors are normalized into stable fingerprints and stored with occurrence counts and context. A human-confirmed resolution and regression-test reference can be attached to a record. The system does not execute arbitrary repair code or rewrite source files. Future self-improvement should use controlled experiments, isolated branches, regression tests, and explicit acceptance criteria.

## Planned critic capabilities

General diagnosis across strategies, automatic proposal generation and acceptance gates for promoting a candidate are planned. The current experiment tests a single predefined change.

## Validation

GitHub Actions installs from the lockfile, checks Ruff syntax and undefined-name rules, compiles source and tests, and runs pytest including the audit suite. The 85% line coverage gate covers `autobacktest.engine`, which implements simulated fills and portfolio accounting.

## Disclaimer

For research and education only. Backtest results do not guarantee future performance and are sensitive to data quality, execution assumptions, liquidity, and overfitting.
