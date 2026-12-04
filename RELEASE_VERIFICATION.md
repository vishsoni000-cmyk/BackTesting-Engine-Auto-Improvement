# Secondary strategy lab verification

The Booming Bulls strategy lab is a separate BTCUSDT and ETHUSDT study. Its saved [report](liquiditymap-ai/results/strategy_lab/report.html), [study JSON](liquiditymap-ai/results/strategy_lab/study.json) and [trade ledger](liquiditymap-ai/results/strategy_lab/trades.csv) are included. To reproduce it, supply the Parquet inputs listed in the [data manifest](liquiditymap-ai/data/edge_history/README.md).

From the repository root, use an activated Python environment and run:

```sh
cd liquiditymap-ai
python -m pip install -r requirements.txt
python -m pytest tests/test_strategy_lab.py tests/test_backtest.py tests/test_edge_experiment.py
python strategy_lab.py --config strategy_protocol.json --out ../runs/strategy_lab_review
python verify_strategy_release.py
```

The verification script checks saved execution results against the source data, and recomputes ledger summaries, replay decisions and the result tables. Consult the [verification source](liquiditymap-ai/verify_strategy_release.py) and [study protocol](liquiditymap-ai/strategy_protocol.json).

## Primary pipeline verification

The [README](README.md) gives the offline demo and the file handoff. The [planted report](examples/planted_flaw/report.html) and [historical replay JSON](examples/last_run/btc_pipeline_result.json) come from the primary pipeline. The [null-control file](examples/planted_flaw/null_control.json) records the trials that determined the false-adoption count. The minimum validation-fills gate uses the existing strategy lab value.

The committed HTML reports passed parser checks, and each relative asset resolved to an existing tracked file. The same check verified Markdown targets in both reviewer documents. Reproduce these checks with `python tools/check_links.py`.
