# AI Strategy Backtesting & Critic Agent
Backtest crypto strategies, review their evidence with an LLM, and replay approved entry filters on chronologically held-out data.

backtest -> evidence packet -> LLM critic (file handoff, validator) -> validated improvement -> sealed test

[![CI](https://github.com/vishsoni000-cmyk/BackTesting-Engine-Auto-Improvement/actions/workflows/ci.yml/badge.svg)](https://github.com/vishsoni000-cmyk/BackTesting-Engine-Auto-Improvement/actions/workflows/ci.yml)

## Run it (no API key, offline, ~1 min)

```bash
python -m tools.make_synthetic --out runs/latest
python -m autobacktest pipeline --card strategies/planted_flaw_ema_cross.json --data runs/latest/synthetic_planted_1.csv --out runs/latest
```

```powershell
python -m tools.make_synthetic --out runs/latest
python -m autobacktest pipeline --card strategies/planted_flaw_ema_cross.json --data runs/latest/synthetic_planted_1.csv --out runs/latest
```

Run the historical BTCUSDT card with `python -m autobacktest pipeline --card spec.json --data btc_1h.csv --out runs/btc`.

## Results

<!-- STATS:START -->

| Replay | Closed fills | Net P&L | Mean net R | Block CI | Verdict |
| --- | ---: | ---: | ---: | --- | --- |
| BTCUSDT training baseline | 97 | -90.72239058399947 | -0.03876986429277531 | [-0.21324750169062162, 0.13464230259719331] | inconclusive (CI spans 0) |
| BTCUSDT validation baseline | 32 | -85.18418190799984 | -0.173515511281083 | [-0.48054765035101976, 0.13831210601047647] | inconclusive (CI spans 0) |
| BTCUSDT test baseline | 35 | -16.921650123999775 | -0.03067544544274388 | [-0.33784884987809655, 0.2998055572798411] | inconclusive (CI spans 0) |
| Planted validation baseline | 1098 | -193.81868109477642 | -0.2193292024701282 | [-0.22491141500103165, -0.21356126501565023] | negative (CI below 0) |
| Planted validation filtered | 45 | 9.221517875379469 | 0.2543220229139237 | [0.24511091384166475, 0.263613643706283] | edge supported |
| Planted test baseline | 1128 | -222.55916267519245 | -0.2172779047483862 | [-0.22344695421069471, -0.21073182278344424] | negative (CI below 0) |
| Planted test selected | 55 | 12.888459323437752 | 0.2601150405430491 | [0.2533070401182601, 0.2670046800145177] | edge supported |
| Planted cost stress | 55 | 10.905160147836364 | 0.22006499901407747 | [0.21325767979805615, 0.2269539491079723] | edge supported |

Null-control false adoptions: 0 of 20.
LLM critic recall: not yet scored (no replies in tests/critic_eval/replies/)

<!-- STATS:END -->

[Planted demo report](examples/planted_flaw/report.html) · [Planted replay results](examples/planted_flaw/improve_result.json) · [BTCUSDT replay results](examples/last_run/btc_pipeline_result.json) · [Null control](examples/planted_flaw/null_control.json) · [Critic score](tests/critic_eval/out/score.json)

## How the critic works

The packet contains chronological training and validation metrics, gross and cost components of trade R, confidence intervals, and entry-time breakdowns by UTC hour, weekday, volatility, relative volume and side. A regression-tree leaf provides another view of training weaknesses. The validator checks cited numbers against packet paths and accepts only filters on entry-time features, UTC hour sets, side or regime.

1. Run `python -m autobacktest evidence --card spec.json --data btc_1h.csv --out runs/llm-review`, then `python -m autobacktest critique --out runs/llm-review`. This creates the handoff prompt while the test split is sealed.
2. Paste `runs/llm-review/critic_prompt.md` into an LLM. Save its JSON as `runs/llm-review/critic_response.json`.
3. Run `python -m autobacktest replay --card spec.json --data btc_1h.csv --out runs/llm-review`. It checks the saved reply, logs rejected items, replays validated proposals and freezes the validation decision before loading the test split.

The offline wrapper uses a labelled rule-based critique when a reply is pending. Validation requires enough fills, positive and higher mean net R, higher net P&L, and profit factor above both one and the baseline. The test report compares the baseline, the frozen selection and a replay with doubled slippage. Use a fresh output directory for a separate run. Saved prompts and replies can be checked with `critique` after a run without reopening the test split.

## Honest limitations

- Historical results cover one asset and a limited regime and sample. The baseline uses the repository crypto cost profile. Funding is unavailable in the supplied candle file.
- Trade returns can be serially dependent. The headline interval resamples blocks of adjacent trades, and the report flags small samples.
- The planted effect and null controls use synthetic prices to validate the critic and adoption protocol. The results supply no evidence of market edge.
- A human provides LLM output through the file handoff. The offline runtime uses a labelled rule-based fallback when the reply is absent. Network use requires the explicit `--auto` flag and both `ANTHROPIC_API_KEY` and `CRITIC_MODEL`.

## Repo map

- `.github/` runs the [CI matrix](.github/workflows/ci.yml).
- `.gitignore` excludes local data, environments and outputs.
- `autobacktest/` contains the [pipeline](autobacktest/pipeline.py), trading engine and primary tests.
- `btc_1h.csv` holds the [historical BTCUSDT candles](btc_1h.csv).
- `context_stats.py` adds contextual analysis to legacy journals.
- `cost_stress.py` reprices legacy journals at varied fees.
- `critic.py` validates evidence and entry rules.
- `critic_prompt.md` contains the legacy journal critic template.
- `download_klines.py` fetches historical candle files.
- `engine-audit/` contains [archived audit inputs](engine-audit/audit/data/BTCUSDT-15m-2025-05.zip).
- `engine-publication/` contains the [publication engine](engine-publication/README.md).
- `eval_critic.py` emits evaluation prompts and scores human-saved replies.
- `examples/` contains the [archived journals](examples/reports/BTCUSDT-hourly-channel-close-confirmed.html), [archived evidence packet](examples/last_run/critic_packet.json) and [planted demo](examples/planted_flaw/report.html).
- `improve.py` replays filters from legacy journals.
- `klines/` contains raw candle files.
- `klines_std/` contains standardized candle files.
- `liquiditymap-ai/` contains the secondary Booming Bulls strategy lab, its [study](liquiditymap-ai/results/strategy_lab/report.html) and the [excluded-input manifest](liquiditymap-ai/data/edge_history/README.md).
- `make_spec.py` writes the historical strategy specification.
- `prep_data.py` prepares historical candle inputs.
- `pytest.ini` sets the default primary test suite.
- `ref_backtest.py` runs the historical reference backtest.
- `requirements.txt` lists the [primary dependencies](requirements.txt).
- `RELEASE_VERIFICATION.md` covers [verification and reproduction](RELEASE_VERIFICATION.md).
- `README.md` describes the primary reviewer workflow.
- `LICENSE` contains the repository license.
- `spec.json` defines the historical BTCUSDT strategy.
- `spec_vwap_long.json` defines the long VWAP example.
- `spec_vwap_short.json` defines the short VWAP example.
- `strategies/` contains the [planted EMA strategy card](strategies/planted_flaw_ema_cross.json).
- `test_context_stats.py` checks journal context statistics.
- `test_cost_stress.py` checks journal fee stress.
- `test_critic.py` checks the legacy critic validator.
- `test_improve.py` checks legacy filter evaluation.
- `tests/` contains [critic evaluation cases](tests/critic_eval/cases.py) and reviewer checks.
- `tools/` contains the synthetic generator and README checks.

## Reproduce/tests

Use Python 3.10 or later. Install the primary requirements once before running offline.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m pytest -q tests test_context_stats.py test_cost_stress.py test_critic.py test_improve.py
python tools/check_links.py
python tools/update_readme_stats.py --check
```

Run the publication suite from `engine-publication/` with `python -m pytest -q tests audit`. The secondary lab has its own dependencies and reproduction steps in the release verification.

To reproduce the null experiment, run `python -m tools.make_synthetic --null-control --out runs/null-control`. To score an LLM, run `python eval_critic.py --emit-prompts`, paste each prompt from `tests/critic_eval/out/` into an LLM, and save the replies under `tests/critic_eval/replies/`. Run `python eval_critic.py --score` and `python tools/update_readme_stats.py` to refresh the score and results block.

## License

[MIT](LICENSE).
