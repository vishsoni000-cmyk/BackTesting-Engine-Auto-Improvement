# Strategy lab release verification

**Pass for the delivered BTCUSDT and ETHUSDT study.** The documented CLI exited 0 in the clean reference environment and reproduced the saved HTML, JSON and CSV byte-for-byte. All 15 replay groups reconciled. All three validation rejections were correct. No product or reference files required changes.

## Commands and scope

From the workspace root, these were the PowerShell commands for the tests, isolated study and read-only diagnostic. The generated temporary directory on this run was `strategy_release_a9d4dea1da7e4629a387a7dac2335f79`.

```powershell
Set-Location liquiditymap-ai
& .\.venv-review-reference\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_strategy_lab.py tests/test_backtest.py tests/test_edge_experiment.py
$reviewOut = Join-Path $env:TEMP ('strategy_release_' + [guid]::NewGuid().ToString('N'))
& .\.venv-review-reference\Scripts\python.exe -BEs .\strategy_lab.py --config .\strategy_protocol.json --out $reviewOut
if ($LASTEXITCODE) {exit $LASTEXITCODE}
foreach ($file in 'study.json','report.html','trades.csv') { $hash = (Get-FileHash (Join-Path $reviewOut $file)).Hash; $ref = (Get-FileHash (Join-Path 'results/strategy_lab' $file)).Hash; if ($hash -ne $ref) {throw $file}; "$file $hash" }
& .\.venv-review-reference\Scripts\python.exe -BEs .\verify_strategy_release.py
```

**9 passed, 12 deprecation warnings.** Each named file ran in full, with three tests apiece. No other pytest suite ran. The strategy tests exercise signal prefix invariance, the study's bracket simulator, tree filtering and validation gates. The backtest tests exercise shared portfolio overlap, costs and equity. Their reclaim and acceptance simulations are separate from this study. The experiment tests cover shared depth lookup and summary metrics. Their bracket simulator and payoff target are also separate.

| Fresh artifact | SHA-256, identical to saved reference |
|---|---|
| study.json | `947232b3f437b34cb6ec80b92925e69428a500bacf94f880770ed2c0cbe8811c` |
| report.html | `a58cd90d62642d1c8b561ca3ccb7ae974c52a595f5fb77ed688cfdd1f522ba1f` |
| trades.csv | `9ed7124e2a6de8f2886ee7c7bcdcb983039c524d8e6eef3f4d45de0305ceb053` |

## Chronology and execution evidence

- **Tested and inspected.** In `strategy_lab.py`, `signals` builds a completed 15-minute candle from three 5-minute candles. Its trailing indicators use data through that close. A prefix-invariance test passed. In `prepare`, the signal bar's open timestamp plus 15 minutes selects the immediately following 5-minute open. The diagnostic checked every prepared order's entry against the archived open. Both archives have complete OHLCV for the required warm-up and study, so the forward-path completeness check excluded no orders for missing data.
- **Tested and inspected.** The UTC boundaries were June 1, October 1, November 1 and December 1, 2025. Every proposal's entire 48-bar maximum outcome window fit its assigned split, including proposals later displaced by the portfolio. An exit timestamp may equal the boundary because it denotes the end of the preceding bar.
- **Directly inspected.** `run` passes only training portfolio fills to `learn`. A depth-two regression tree fits their net R using range/ATR, relative volume, ATR percent and directional trend/ATR. `filtered` drops proposals in the selected leaf before portfolio replay. `passes` receives only the two validation summaries and the minimum fill count. Adoption is assigned before either test replay and has no dependency on test results. **Tested.** All three saved choices agreed with an independent gate calculation. November selected and baseline ledgers were identical in every field except stage.
- **Tested and inspected.** The study's own `simulate` gives the stop priority when both barriers are touched intrabar, fills an adverse opening gap at the open and caps a favorable opening gap at the target. An otherwise open position exits at the final close. The last rule was directly inspected.
- **Tested and inspected.** Each call to `backtest.portfolio` starts at 10,000 USDT and enforces one position across both symbols for that strategy and replay. Entry at the previous exit time is allowed. The diagnostic checked non-overlap, running equity and quantity on training and every exported replay. Quantity uses 0.5% of current equity at risk, capped at 2× leverage.
- **Tested and inspected.** For these market entries, both legs pay 4.5 bps taker fees and 2 bps ordinary slippage. Each leg adds linear depth impact when usable depth exists. `edge_experiment.before` takes the latest strictly earlier snapshot up to two minutes old, asks for buys and bids for sells. Missing, stale, nonpositive or nonfinite side depth gives zero added impact. Funding uses signed quantity times archived rate times the candle-open price proxy for payments in (entry, exit]. The diagnostic recomputed gross, fees, slippage including impact, funding and net for every replay. Stress applies 2× to fee rates, ordinary slippage and modeled impact. Funding keeps its original rate. Compounding changes quantity, so individual stress debits need not be twice their baseline amounts.

## Ledger reconciliation

**Tested.** The CSV has 2,572 rows and 37 fields. The independent check grouped by `strategy` and `stage`, using `net` and `risk` to reconstruct R and cross-check the exported `R`. Fills count every row in that replay. Wins have strictly positive net USDT. A zero counts in the win-rate denominator and mean R, contributing to neither gross gains nor absolute losses in net profit factor. Profit factor is undefined without a losing fill. Empty replays have undefined win rate and mean R and zero net USDT. The JSON uses null and the HTML uses an em dash for undefined metrics.

All five metrics agreed with `study.json` within relative tolerance 1e-10 and absolute tolerance 1e-9. Every displayed value below matched the corresponding HTML cell. Baseline and selected test rows are combined **only for display** after checking them separately.

| Strategy | Replay | Fills | Win rate | Net USDT | Profit factor | Mean net R |
|---|---|---:|---:|---:|---:|---:|
| EMA cross | Validation baseline | 143 | 39.2% | −1,112.64 | 0.75 | −0.185 |
| | Validation critic | 141 | 40.4% | −924.03 | 0.79 | −0.142 |
| | Test baseline and selected, each | 153 | 35.9% | −2,055.24 | 0.60 | −0.310 |
| | Test selected double costs | 153 | 32.0% | −3,464.11 | 0.39 | −0.572 |
| Channel breakout | Validation baseline | 181 | 39.8% | −1,697.07 | 0.72 | −0.207 |
| | Validation critic | 178 | 39.9% | −1,639.33 | 0.72 | −0.197 |
| | Test baseline and selected, each | 176 | 34.7% | −2,585.56 | 0.56 | −0.344 |
| | Test selected double costs | 176 | 29.5% | −4,032.15 | 0.38 | −0.595 |
| Band reentry | Validation baseline | 191 | 37.2% | −2,332.01 | 0.60 | −0.278 |
| | Validation critic | 184 | 36.4% | −2,375.85 | 0.58 | −0.296 |
| | Test baseline and selected, each | 189 | 33.3% | −2,946.77 | 0.49 | −0.368 |
| | Test selected double costs | 189 | 29.6% | −4,407.87 | 0.31 | −0.616 |

## Critic findings and decisions

**Tested.** The export omits training trades. The diagnostic rebuilt them with `prepare` and `portfolio`, applied the conditions printed in the report to their features, and independently calculated each subgroup's arithmetic mean of net/risk. The five training summary metrics, gross R and cost drag also reconciled. All validation baselines had defined profit factors. Every candidate cleared 30 fills. Adoption additionally required positive mean R, improvements in mean R and net USDT, and profit factor strictly above both 1 and the baseline.

| Proposed skip condition | Skipped training fills / mean R | Other training fills / mean R | Validation verdict |
|---|---:|---:|---|
| EMA, ATR percent ≤ 0.125803 | 69 / −1.058 | 561 / −0.313 | Reject. Net improved by 188.61 USDT at display precision, mean R improved, and PF rose from 0.754273 to 0.790370. Expectancy stayed negative and PF stayed below 1. |
| Channel, ATR percent ≤ 0.123032 | 78 / −1.265 | 700 / −0.334 | Reject. Net and mean R improved. PF rose from 0.717796 to 0.723067. Expectancy stayed negative and PF stayed below 1. |
| Band, ATR percent ≤ 0.178957 and directional trend/ATR ≤ −0.766274 | 101 / −1.050 | 713 / −0.289 | Reject. Net and mean R worsened. Expectancy stayed negative. PF fell from 0.601184 to 0.579656 and stayed below 1. |

## Outstanding issues by submission impact

1. **Handoff dependency.** Verification covers the supplied local archives. The clean-install record notes that Git ignores the six study input files. A source-only handoff needs the archives supplied separately. Regeneration from upstream remains unverified.
2. **Low, future compatibility.** The selected tests and study completed with NumPy timedelta deprecation warnings in the reference environment. No warning affected the recorded results.

## Final reviewer handoff

**READY WITH LIMITATIONS for the supplied ZIP.** The recipient can run the demonstrated study using the six enclosed, hash-checked archives. The final check used a separate temporary project directory and a fresh Windows CPython 3.14.3 environment with pandas 2.3.3. Environment creation required permission to run Python’s bootstrap outside the verification sandbox. Installation and `pip check` succeeded. The README study command ran on the extracted project and reproduced the three reference SHA-256 values above. The same three test files passed again (9 tests, 12 warnings).

The local report was **checked as markup and relative paths only**. All three named strategy sections contain a critic finding, validation decision and result table. The 15 replay rows reconcile with the saved metrics. Resolving the report’s two links relative to the HTML opened a readable CSV (2,572 rows, 37 fields) and a JSON study with all three strategy records. The review browser blocked local file URLs. Visual layout and interactive link behavior remain unverified. To close that item, extract the ZIP, open the HTML in a desktop browser, scroll through the three tables and select **Trade ledger** and **Protocol and results**.

Use the complete ZIP for the handoff. A Git-only copy would omit the inputs. Rebuilding the data from an empty directory remains unverified and is unnecessary with this package. If fresh acquisition becomes a requirement, run the builders separately and compare all six hashes before using the regenerated data. For future dependency upgrades, rerun the selected tests and artifact comparisons against the hashes above, paying particular attention to the timedelta warnings. The reference install command pins pandas to reproduce the ledger exactly.

**Presentation estimate:** about four minutes using the [EMA walkthrough](README.md). Environment setup and study execution are separate from presentation time.
