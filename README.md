# AI Strategy Backtesting & Critic Agent

Run chronological crypto strategy backtests and review their trade evidence with a file-based critic.

## Repo map

- [autobacktest/](autobacktest/__main__.py) contains the engine, CLI, chronological splits, reports and engine tests.
- [tests/critic_eval/](tests/critic_eval/test_eval.py) contains the critic evaluation harness.
- [examples/reports/](examples/reports/BTCUSDT-hourly-channel-close-confirmed.html) contains archived BTCUSDT journals.
- [examples/last_run/](examples/last_run/critic_packet.json) contains an archived evidence packet and its review and replay artifacts.
- [spec.json](spec.json) and [btc_1h.csv](btc_1h.csv) are the primary strategy and historical data.
- [spec_vwap_long.json](spec_vwap_long.json) and [spec_vwap_short.json](spec_vwap_short.json) are additional strategies.
- [klines/](klines/BTCUSDT-1h-2024-12.csv) and [klines_std/](klines_std/BTCUSDT-1h-2024-12.csv) contain raw and standardized candles.
- [critic.py](critic.py), [critic_prompt.md](critic_prompt.md), [eval_critic.py](eval_critic.py) and [improve.py](improve.py) support critic review and evaluation.
- [context_stats.py](context_stats.py) and [cost_stress.py](cost_stress.py) augment archived journals.
- [make_spec.py](make_spec.py), [prep_data.py](prep_data.py), [download_klines.py](download_klines.py) and [ref_backtest.py](ref_backtest.py) prepare and verify inputs.
- [engine-publication/](engine-publication/README.md) and [engine-audit/](engine-audit/audit/data/BTCUSDT-15m-2025-05.zip) contain the publication engine and audit data.
- [liquiditymap-ai/](liquiditymap-ai/strategy_lab.py) contains the secondary Booming Bulls strategy lab.
- [RELEASE_VERIFICATION.md](RELEASE_VERIFICATION.md) explains how to reproduce the secondary study.
- [LICENSE](LICENSE) covers the source.

Generated journals and critic artifacts go to the ignored directory `runs/latest/`. The original engine CLI retains journal directories identified by run ID.

## Secondary strategy lab

Open the [study report](liquiditymap-ai/results/strategy_lab/report.html), [study JSON](liquiditymap-ai/results/strategy_lab/study.json) or [trade ledger](liquiditymap-ai/results/strategy_lab/trades.csv). The [data manifest](liquiditymap-ai/data/edge_history/README.md) lists the excluded local inputs by SHA-256.
