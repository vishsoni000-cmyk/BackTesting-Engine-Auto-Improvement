# Booming Bulls strategy lab

**[Open the finished strategy-and-critic report](liquiditymap-ai/results/strategy_lab/report.html)** in a browser. The lab backtests three trading rules on historical BTCUSDT and ETHUSDT perpetual futures. For each rule, a supervised decision tree learns which entries lost the most on average. The lab then replays the strategy with those entries skipped. **All three suggestions were rejected on validation**, so the November test used the original rules.

Inspect the [study JSON](liquiditymap-ai/results/strategy_lab/study.json) for the learned conditions, decisions, settings and metrics. For individual fills, open the [trade ledger](liquiditymap-ai/results/strategy_lab/trades.csv) and filter by `strategy` and `stage`. Each validation or test replay has its own rows, with entry and exit prices, fees, slippage, funding, net P&L and `R` (net P&L divided by the trade’s initial risk).

**Delivery verdict: READY WITH LIMITATIONS.** The packaged study reproduced all three artifacts byte-for-byte. Report markup, table values and linked files passed inspection. Browser rendering still needs a visual check. [Release verification and limitations](RELEASE_VERIFICATION.md)

## Four-minute EMA demonstration

Extract the complete reviewer ZIP before opening the report so its adjacent files are available. Open **Ema Cross** in [report.html](liquiditymap-ai/results/strategy_lab/report.html). Keep [study.json](liquiditymap-ai/results/strategy_lab/study.json) beside it. The settings are under `protocol` and `execution`. All EMA figures below come from `strategies.ema_cross`, with replay names matching the report.

1. **Trading rule and execution · about one minute.** From June through November 2025 UTC, the rule traded BTCUSDT and ETHUSDT perpetual futures. A completed 15-minute candle triggered a long when the 8-bar EMA crossed above the 24-bar EMA, or a short on the reverse cross. Entry used the next five-minute open. Each replay started with 10,000 USDT and allowed one position across the two markets. The stop was 1.5 average true ranges (ATR) away. The target was twice that distance, with the stop taking priority if both were touched in one bar. Positions lasted at most 48 five-minute bars. Sizing risked 0.5% of current equity, capped at 2× leverage. Each leg incurred a 4.5-basis-point taker fee and 2 basis points of slippage, plus impact where depth was available. Positions crossing funding times incurred the signed funding payment. [Signal and exit rules](liquiditymap-ai/strategy_lab.py) · [Portfolio and costs](liquiditymap-ai/backtest.py)
2. **Training baseline · June–September.** Read `training` in the JSON. The original rule filled 630 trades, won 34.4%, and lost 6,578.11 USDT. Its average trade earned +0.002R before costs and −0.395R after costs. One R is the amount initially at risk on a trade. This puts trades of different sizes on a common scale.
3. **Weakness and proposed change · training only.** Read the report’s **Critic finding**. A depth-two regression tree grouped completed training trades by entry-time features and compared their average net R. Its weakest group had 69 fills averaging −1.058R, versus −0.313R across the other 561. Its proposed rule was to skip a crossover when the 14-bar ATR was **at or below 0.125803% of the signal candle’s closing price** (as printed in `rule`). The next step was to replay that entry filter on a later month.
4. **Validation · October.** Compare the first two EMA rows. Fills went from 143 to 141, win rate from 39.2% to 40.4%, mean net R from −0.185 to −0.142, and net P&L from −1,112.64 to −924.03 USDT. Profit factor (total winning net USDT divided by absolute losing net USDT) rose from 0.75 to 0.79. The filter cleared the 30-fill minimum and improved all three comparison metrics. Two absolute gates failed: mean net R had to exceed zero and profit factor had to exceed one. The October decision therefore retained the crossover with all eligible entries.
5. **Final test · November.** Point to **Test selected** and **Test baseline**. Both replayed the frozen original EMA rule: 153 fills, 35.9% wins, −0.310R per fill and −2,055.24 USDT. Doubling fees, ordinary slippage and depth impact took that policy to −3,464.11 USDT. To inspect individual trades, follow **Trade ledger** and filter `strategy = ema_cross` and one `stage` at a time. The CSV contains validation and final-test fills. Training summaries and subgroup counts are saved in the JSON.

## Written requirements and evidence

| Requirement | Implementation | What to inspect |
| --- | --- | --- |
| Historical backtesting | [signals, prepare and simulate](liquiditymap-ai/strategy_lab.py) and [portfolio](liquiditymap-ai/backtest.py) | Pick one validation replay in the [ledger](liquiditymap-ai/results/strategy_lab/trades.csv) for timestamps, fills, costs and net returns. |
| AI performance evaluation | [learn and run](liquiditymap-ai/strategy_lab.py) fit a regression tree to training net R | Each strategy’s `training`, `training_gross_R` and `training_cost_R` in the [study](liquiditymap-ai/results/strategy_lab/study.json). |
| Weakness identification | [learn](liquiditymap-ai/strategy_lab.py) selects the losing leaf with the lowest average net R | Each **Critic finding** in the [report](liquiditymap-ai/results/strategy_lab/report.html) compares the subgroup with the remaining training fills. |
| Improvement suggestions | [filtered, passes and run](liquiditymap-ai/strategy_lab.py) replay the proposed skip rule and gate adoption | Compare **Validation baseline** and **Validation critic** in the [report](liquiditymap-ai/results/strategy_lab/report.html), then check `adopted` in the [study](liquiditymap-ai/results/strategy_lab/study.json). |

## Reproduce the study in PowerShell

Extract the ZIP. In File Explorer, open the folder containing this README and the `liquiditymap-ai` folder. Type `powershell` in the address bar and press Enter. This starts PowerShell in the folder the commands below expect. If you are using the original workspace on this PC, you can instead run `Set-Location -LiteralPath 'C:\Users\Admin\Documents\ChatGPT\Booming Bulls' -ErrorAction Stop` from any PowerShell prompt.

The package includes the [six archived Parquet files](#data-required-for-a-reviewer-handoff). For a fresh installation, use 64-bit CPython 3.14.3 and a new environment directory. The pandas version below is specific to reproducing this study. The project-wide requirements also install packages for other research tools.

```powershell
Set-Location -LiteralPath .\liquiditymap-ai -ErrorAction Stop
py -3.14 -m venv .venv-review-reference
if ($LASTEXITCODE) { throw 'Environment creation failed' }
.\.venv-review-reference\Scripts\python.exe -m pip install --no-compile -r .\requirements.txt pandas==2.3.3
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
$studyOut = Join-Path $env:TEMP ('strategy_lab_' + [guid]::NewGuid().ToString('N'))
.\.venv-review-reference\Scripts\python.exe -Es .\strategy_lab.py --config .\strategy_protocol.json --out $studyOut
if ($LASTEXITCODE) { throw 'Study failed' }
foreach ($name in 'report.html', 'study.json', 'trades.csv') {
    $saved = (Get-FileHash -LiteralPath (Join-Path .\results\strategy_lab $name)).Hash
    $fresh = (Get-FileHash -LiteralPath (Join-Path $studyOut $name)).Hash
    [pscustomobject]@{ File = $name; SHA256 = $fresh; MatchesReference = ($fresh -eq $saved) }
}
```

### Run the engine tests on Windows

From the repository root in Command Prompt, with the engine's test dependencies installed, run these commands.

```cmd
pip install -e engine-publication --no-deps
cd engine-publication && set "PYTHONPATH=src" && py -m pytest tests -q
```

## Critic evaluation

Run these commands from the repository root with the publication engine's dependencies and pytest installed.

```powershell
py -m pytest tests/critic_eval -q
py eval_critic.py --emit-prompts
py eval_critic.py --score
```

Send each generated `tests/critic_eval/out/<case>_prompt.md` to the critic and save its JSON reply as
`tests/critic_eval/replies/<case>.json`. To compare up to three runs, use `<case>.1.json`,
`<case>.2.json` and `<case>.3.json`. The unnumbered file serves as run one when `<case>.1.json`
is absent.

Recall counts the required packet paths cited in weakness evidence. The validator separately
checks the reply and its evidence values. Agreement is the share of required paths cited in
every available run and is reported when at least two replies exist. Overall mean recall
weights scored cases equally.

To request one reply per case through the critic's Anthropic integration, set
`ANTHROPIC_API_KEY` and `CRITIC_MODEL` in the environment, then run:

```powershell
py eval_critic.py --auto
```

## What the critic tests

Signals use completed 15-minute candles, with entry at the next five-minute open. The [implementation](liquiditymap-ai/strategy_lab.py) defines three strategies.

| Strategy | Entry signal |
| --- | --- |
| `ema_cross` | Go long when the 8-bar exponential moving average crosses above the 24-bar average, or short on a downward cross. |
| `channel_breakout` | Go long on the first close above the prior 20-bar high, or short on the first close below the prior 20-bar low. |
| `band_reentry` | Fade a return across the breached edge of a 20-bar, two-standard-deviation band. Go long after a close below the lower band returns to or above it, or short on the reverse move from above the upper band. |

The [study protocol](liquiditymap-ai/strategy_protocol.json) assigns three consecutive UTC periods to different decisions.

1. **Train, June–September 2025.** Fit one regression tree per strategy to net R per historical fill. The tree uses candle range in average true range (ATR) units, relative volume, ATR as a percentage of price, and trend in ATR units aligned with trade direction. Its only proposed change is to skip entries matching the leaf with the lowest mean net R, provided that leaf is a losing subgroup. For example, the EMA tree found 69 low-volatility fills averaging −1.058R, compared with −0.313R for the other 561.
2. **Validate, October 2025.** Replay both the baseline and the proposed filter. Adoption requires at least 30 filtered fills, positive mean net R, higher mean net R and net USDT than the baseline, and a profit factor above both 1 and the baseline’s defined profit factor.
3. **Test, November 2025.** Freeze the validation choice and replay it alongside the baseline on held-out data. A separate stress replay doubles fees, slippage and modeled depth impact.

| Saved decision | Validation mean net R, baseline → filter | Reason |
| --- | ---: | --- |
| EMA cross · reject | −0.185 → −0.142 | Skipping low-ATR entries reduced the loss per fill, but expectancy stayed negative. |
| Channel breakout · reject | −0.207 → −0.197 | Its low-ATR filter also left expectancy negative. |
| Band reentry · reject | −0.278 → −0.296 | Skipping entries with low ATR and an opposing trend worsened expectancy. |

## Data required for a reviewer handoff

Supply the project source and the four readable JSON files in `liquiditymap-ai`: `strategy_protocol.json`, `backtest_config.json`, `protocol.json` and `edge_protocol.json`. The last two are read during shared-module imports. Place the following six files in `liquiditymap-ai/data/edge_history/`. These SHA-256 hashes identify the exact local inputs used for the comparison.

| File | SHA-256 |
| --- | --- |
| BTCUSDT.parquet | `1e127e3229528eef31ca20f1ebdd64c9e6c782dd2153d674a2e4b42ecb9939ad` |
| ETHUSDT.parquet | `de79dd99b7e2b463ba432255bd479ec77c704877ee607e8e171d6e9e57ebd983` |
| BTCUSDT_funding.parquet | `d9d40b27a3847ceb824f1d9642f5db908f0efe8f831a92e37da779fb0e4544c5` |
| ETHUSDT_funding.parquet | `0170a4dc4b7a8c3d36231ad81cb5a066eee05c4ffb98126bfeb88fd7cf0216cb` |
| BTCUSDT_depth.parquet | `4803d9122e658c151cc8d84560f352be27796a8f1232bc698c96f477ab900a25` |
| ETHUSDT_depth.parquet | `672e98566f28ed76439a6d5a90955dfca1d21e339da332d248c0e30ebabc5fc7` |

For each symbol, the local archive has 61,632 five-minute candles from May 1 through November 30, 2025 UTC. All 52,848 expected bars from May 31 at 12:00 through November 30 at 23:55 have complete OHLCV, including the 12-hour warm-up for 48 completed 15-minute bars. Each funding file has 642 observations, with 549 inside the study. The largest gap including both period boundaries is 8 hours and 16 milliseconds (9 hours allowed). Every payment has a candle-open price within the five-minute lookup window.

Each depth file has 252,243 observations from September 1 at 00:00:07 through November 30 at 23:59:32 UTC. The files themselves are required. For each entry and exit, the model uses the latest strictly earlier snapshot up to two minutes old, taking ask depth for a buy and bid depth for a sell. An absent or stale snapshot, or nonpositive or nonfinite depth on that side, gives zero additional modeled impact for that leg. Fees and ordinary slippage still apply. June through August therefore have no depth impact.

**Delivery inventory.** The reviewer ZIP includes these six original archives, both reviewer documents, the study source and shared imports, configuration, requirements, the selected tests and their configuration, the verification script and all three reference outputs. The workspace Git index is empty and the data are ignored, so use the ZIP for delivery. Regeneration from upstream remains unverified. The included archives support the full demonstration offline after dependency installation. See the [release verification](RELEASE_VERIFICATION.md) for commands, ledger reconciliation and outstanding limitations.

## Execution

The run reads local five-minute candles, funding and depth snapshots from [data/edge_history](liquiditymap-ai/data/edge_history/). It uses [backtest.py](liquiditymap-ai/backtest.py) for portfolio execution with the [execution settings](liquiditymap-ai/backtest_config.json), and [edge_experiment.py](liquiditymap-ai/edge_experiment.py) for depth lookup and summary metrics. Run from the full `liquiditymap-ai` directory so shared imports can read their local configuration. The strategy-import UI, sibling engines and separate squeeze experiments require no reviewer setup for this study.

## Clean-environment comparison

On Windows 10 build 19045, AMD64, the original environment used CPython 3.14.3 and enabled system packages. The clean runs used the same base interpreter with system packages disabled. The CLI flag `-Es` ignores Python environment variables and disables the user package directory. Each run used an explicit `--out` because the default destination holds the reference artifacts.

The first clean install used the [declared requirements](liquiditymap-ai/requirements.txt) as written. It selected pandas 3.1.2 and ran to completion. Both the HTML and JSON matched the reference bytes, including all learned rules, adoption decisions and metrics. The two CSVs contained the same 37 columns and 2,572 rows in the same order, with identical timestamps and counts for all 15 strategy/replay combinations. Only `volume_ratio` differed, in 2,077 rows. Its largest absolute difference was 8.2 × 10⁻¹⁴. All fill prices, costs, returns and other CSV fields matched exactly.

The difference arises in pandas volume aggregation. On identical five-minute BTC volume inputs, the 15-minute sums and the shifted 20-bar rolling means differed between environments. For the October 26 09:30 UTC BTC entry, the numerator was 6455.094999999999 in both. The preceding mean was 255.6178499999998 with pandas 2.3.3 and 255.61785000000063 with 3.1.2. The resulting ledger values were 25.252911719584546 and 25.252911719584464. The comparison uses exact file hashes throughout.

The second fresh install added only the pandas version to the install command. It reproduced the reference 15-minute volumes and rolling means for the entire BTC history and all three saved artifacts byte-for-byte. Both CLI runs exited 0. The second emitted NumPy timedelta deprecation warnings. Its `pip check` passed. A runtime audit of each environment found that its own site-packages directory supplied every loaded third-party module.

| Artifact | Reference and pandas 2.3.3 run SHA-256 | Unconstrained run SHA-256 |
| --- | --- | --- |
| report.html | `a58cd90d62642d1c8b561ca3ccb7ae974c52a595f5fb77ed688cfdd1f522ba1f` | Same |
| study.json | `947232b3f437b34cb6ec80b92925e69428a500bacf94f880770ed2c0cbe8811c` | Same |
| trades.csv | `9ed7124e2a6de8f2886ee7c7bcdcb983039c524d8e6eef3f4d45de0305ceb053` | `ce4b35030f6b396f177eb25507e9abcb9dc1e153bab2c7a1f0c19bcc2b2c0c2d` |

**Recorded commands** (PowerShell, from the workspace root). These output directories were new for the review. Use the unique output path in the quick start for subsequent runs.

```powershell
Set-Location -LiteralPath .\liquiditymap-ai
py -3.14 -m venv .venv-review
.\.venv-review\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv-review\Scripts\python.exe -Es .\strategy_lab.py --config .\strategy_protocol.json --out .\results\strategy_lab_review_declared

py -3.14 -m venv .venv-review-reference
.\.venv-review-reference\Scripts\python.exe -m pip install --no-compile -r .\requirements.txt pandas==2.3.3
.\.venv-review-reference\Scripts\python.exe -Es .\strategy_lab.py --config .\strategy_protocol.json --out .\results\strategy_lab_review_reference
```

**Observed imports in the exact-match run** (pip 25.3). The numerical, model and Parquet stack loaded numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.9.1, pyarrow 26.0.1, joblib 1.6.0 and threadpoolctl 3.8.0. Shared imports also loaded duckdb 2.0.1, aiohttp 3.14.5 and websockets 17.4. Other loaded distributions were aiohappyeyeballs 2.7.1, aiosignal 1.4.0, attrs 26.1.0, charset-normalizer 3.5.3, cloudpickle 3.1.3, frozenlist 1.8.0, idna 3.20, multidict 7.2.1, narwhals 2.30.0, propcache 0.5.4, python-dateutil 4.0.0, pytz 2026.6, tzdata 2026.6 and yarl 1.25.1. The unconstrained run used pandas 3.1.2 and did not load pytz. The other observed versions matched.
