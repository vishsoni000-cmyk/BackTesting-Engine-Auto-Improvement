# HARD RULES

1. Signals use data with index <= t only; fills at the NEXT bar open.
2. If SL and TP are both hit within one bar, take the worse outcome for the strategy.
3. Every cost rate comes from `config/costs.yaml`, never hardcoded.
4. Every default the system chooses goes into the AssumptionsLedger with the field name and value.
5. Unsupported strategy constructs raise UnsupportedError; never approximate.
6. No function in this package may estimate or invent a number.

<!-- STATE START -->
P1-P2 spec, data, costs, causal engine, and gated metrics complete. Parquet requires a pandas-compatible engine. End-of-data positions stay open.
P3-P5 chronological 60/20/20 splits with purge gaps, seeded Monte Carlo, doubled slippage, sensitivity, CLI, and reports complete. Reports check numeric claims. Critic packs use train and validation only.
P6a-P6b add long and short entries, price/fraction/ATR exit distances, next-bar trailing, maker/taker fees, spot/perp funding, capital limits, UTC-day annualization, timestamp units, and Binance conversion. Crypto uses maker 0.0002, taker 0.0005, and slippage 0.0001 in pct mode. The base cost block is zero by design.
P08-P08d validator adds purged walk-forward folds, a final batch holdout with a 30-trade default floor, paired net-R bootstrap, deflated Sharpe, critic-safe JSON, and DataFrame hashing. All attempted hypotheses are logged and counted. Tests isolate trials with AUTOBACKTEST_TRIALS_PATH. Strategy parsing awaits the strategy text and CATALOG JSON.
P09a adds UTC-day VWAP, signal-bar indicator stops, R-multiple targets, per-trade risk, and skipped entry counts. P09b adds next-bar R trailing and trade activation fields. Both BTCUSDT specs were regenerated at the project root. All 23 tests in test_p09a.py passed.
P11 adds the HTML dashboard with gated test data. P12 adds improve with a pooled edge gate, external hypotheses, and trial logging. P13 adds plain-English results with deltas and acceptance gates, time-stop and indicator-length exploration, and a validated improved spec for accepted changes.
<!-- STATE END -->
