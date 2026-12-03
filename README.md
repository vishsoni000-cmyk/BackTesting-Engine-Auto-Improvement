# AI Strategy Backtesting & Critic Agent

**[View the interactive BTCUSDT report in your browser](https://rawcdn.githack.com/vishsoni000-cmyk/BackTesting-Engine-Auto-Improvement/9416227b0f9b070c5d790ec7d620c9bee8358f31/BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic-improve-context.html)**

If you see the **One more step** screen, click the red **Open the page** button to view the report.

A pipeline that backtests a cryptocurrency strategy on historical data, audits the result, stresses it, has an AI reviewer critique it, and then tests one proposed improvement under a pre-registered rule. It is built to say "no" when the evidence says no.

- **Asset / data:** BTCUSDT, 60-minute candles, 2025-05-01 to 2025-11-30 (5,136 bars), `btc_1h.csv`
- **Strategy under test:** EMA-filtered channel breakout. Buy on a close above the preceding 48 highs and above EMA(200); short on a close below the preceding 48 lows and below EMA(200). Next-open fills. Stop 1.5% and target 3% from fill.
- **Costs:** 10 bps taker fee per side, fixed slippage 5 bps, spread 2 bps. Funding is **not modeled**.
- **Engine:** `autobacktest` v0.1.0 (pre-existing, treated as read-only from stage 2 onward).

---

## 1. Headline result

| Item | Value |
|---|---|
| Closed trades | 70 (27 wins, 43 losses, win rate 38.57%) |
| Closed net P&L at 10 bps per side | **−935.84 USDT** (marked P&L −896.10 incl. 39.74 open) |
| Gross P&L at fill prices | +384.89 USDT |
| Fees / slippage inside fills | 1,280.99 / 640.49 USDT (fees = 332.82% of absolute gross P&L) |
| Break-even fee | **2.64 bps per side** (configured: 10) |
| Net expectancy per trade | −13.37 USDT, 95% bootstrap CI [−66.30, +41.38], t = −0.48 |
| Gross expectancy per trade | +4.80 USDT, 95% CI [−48.05, +59.51], t = 0.17 |
| Trades needed to detect a 0.1R expectancy | about 2,319 (have 70) |
| Planned vs realized stop | 1.50% planned, 1.92% realized (+28.04%) |
| Realized payoff vs break-even win rate | payoff 1.41, break-even win rate 41.4%, actual 38.6% |
| Long / Short gross | −397.00 / +733.09 (34 and 36 trades, not a finding) |
| Buy and hold, same window | −432.95 USDT, max drawdown −34.76% (strategy: −21.85%) |
| Random-entry Monte Carlo (approximate) | strategy at the 88.5th percentile of 1,000 runs; not significant |
| Frozen improvement `range_pct > 0.922` | **FAIL** (trial 1): 39 of 70 trades kept, expectancy −13.37 → −14.61 |
| AI critic verdict | **REJECT** (validated) |

**One-line conclusion:** this configuration is not tradable at the configured costs, and the sample cannot distinguish its gross edge from zero.

---

## 2. Architecture

```
 autobacktest engine ──► base report (HTML with embedded `runs` JSON)
                               │
        audit_report.py ◄──────┤  5 integrity checks (read-only)
                               ▼
        cost_stress.py  ──►  <stem>-cost-stress.html
                               │   + Cost stress section, + Execution realism section
                               ▼
        critic.py packet ──►  critic_packet.json  (+ critic_prompt.md)
                               │
                       [ AI reviewer, offline ]  ──► critic_response.json
                               │
        critic.py validate ─►  critic_validated.json  (grounding + look-ahead checks)
        critic.py render   ─►  <stem>-cost-stress-critic.html
                               ▼
        improve.py       ──►  frozen_rule.json, trials.jsonl, improve_result.json
                               │   + Before / After card  → <stem>-...-improve.html
                               ▼
        context_stats.py ──►  <stem>-...-improve-context.html   (final report)
                                 + long/short, monthly, buy-and-hold, CIs, Monte Carlo
```

Design rule: every stage after the engine is a **post-processor**. It reads a finished report, never edits it, and writes a new HTML file with one new `<section>`. The embedded `runs` JSON and the original `<script>` blocks are not touched by these stages.

---

## 3. Folder layout and file reference

[View the final report online](https://rawcdn.githack.com/vishsoni000-cmyk/BackTesting-Engine-Auto-Improvement/9416227b0f9b070c5d790ec7d620c9bee8358f31/BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic-improve-context.html) or [open its GitHub file page](BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic-improve-context.html) to download a copy.

If you see the **One more step** screen, click the red **Open the page** button to view the report.

All five HTML reports are in the repository root. Each stage adds a section to the preceding report.

| Report | What it contains |
| --- | --- |
| [Base backtest](BTCUSDT-hourly-channel-close-confirmed.html) | Trades, equity, metrics, execution settings, and the engine review. |
| [Cost stress](BTCUSDT-hourly-channel-close-confirmed-cost-stress.html) | Fee sensitivity, break-even fees, and planned versus realized execution. |
| [AI critic](BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic.html) | The validated review and its supporting evidence. |
| [Improvement trial](BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic-improve.html) | Before-and-after results for the frozen rule. |
| [Final report with context](https://rawcdn.githack.com/vishsoni000-cmyk/BackTesting-Engine-Auto-Improvement/9416227b0f9b070c5d790ec7d620c9bee8358f31/BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic-improve-context.html) | All preceding sections, plus monthly and long/short results, buy-and-hold performance, confidence intervals, and the random-entry comparison. |

### Engine and market data

| Repository path | Role |
| --- | --- |
| [engine-publication/audit/hourly_channel.py](engine-publication/audit/hourly_channel.py), [engine-publication/src/autobacktest/](engine-publication/src/autobacktest/) | The script and engine package that generated the base report. The script aggregates 15-minute spot candles into hourly bars and runs the channel strategy. |
| [engine-publication/audit/get_history.py](engine-publication/audit/get_history.py), [engine-publication/audit/run.py](engine-publication/audit/run.py), [engine-audit/audit/data/](engine-audit/audit/data/) | The download script verifies the monthly spot archives. The history loader reads the seven BTCUSDT archives for May through November 2025. |
| [autobacktest/](autobacktest/), [autobacktest/tools/audit_report.py](autobacktest/tools/audit_report.py) | The top-level engine package includes its CLI, configuration, prompts, tests, and the tool that runs five integrity checks on the base report. |
| [download_klines.py](download_klines.py), [klines/](klines/), [prep_data.py](prep_data.py), [klines_std/](klines_std/), [btc_1h.csv](btc_1h.csv) | The download script fetches hourly BTCUSDT futures data into `klines/`. The preparation script standardizes each month in `klines_std/` and combines the months into `btc_1h.csv` for the context statistics. |

### Analysis scripts, tests, and saved results

| Files in the repository root | Role |
| --- | --- |
| [cost_stress.py](cost_stress.py), [test_cost_stress.py](test_cost_stress.py) | Calculate and test fee sensitivity, break-even fees, and execution realism. |
| [critic.py](critic.py), [test_critic.py](test_critic.py) | Build the evidence packet, validate the reviewer's reply, and render the critic section. |
| [critic_prompt.md](critic_prompt.md), [critic_packet.json](critic_packet.json) | Instructions and numerical evidence supplied to the reviewer. |
| [critic_response.json](critic_response.json), [critic_validated.json](critic_validated.json) | The saved reviewer reply and the validator's findings. |
| [improve.py](improve.py), [test_improve.py](test_improve.py) | Freeze the proposed rule, compare trade outcomes, and apply the pre-registered pass criteria. |
| [frozen_rule.json](frozen_rule.json), [trials.jsonl](trials.jsonl), [improve_result.json](improve_result.json) | The rule and its hash, the trial log, and the before-and-after results. |
| [context_stats.py](context_stats.py), [test_context_stats.py](test_context_stats.py) | Generate and test the context statistics appended to the final HTML report. |

---

## 4. Setup (Windows)

1. Install Python 3.14 from python.org. Use the `py` launcher for **every** command (`py -m ...`). The bare `python` command opens the Microsoft Store stub on this machine.
2. Install pytest: `py -m pip install pytest`
3. Open Command Prompt and go to the project root:
   ```
   cd "C:\Users\Admin\Documents\ChatGPT\Booming Bulls"
   ```
4. Keep `btc_1h.csv` in this folder (used by `context_stats.py`).

No other third-party packages are needed by the post-processors; they use the standard library. (`auto` mode uses `urllib`.)

---

## 5. Quick start: rebuild the final report from the base report

Run these from the project root, one at a time. File names are fixed by each script's naming rule (`<stem>-cost-stress`, `-critic`, `-improve`, `-context`).

```
py autobacktest\tools\audit_report.py "BTCUSDT-hourly-channel-close-confirmed.html"
py cost_stress.py "BTCUSDT-hourly-channel-close-confirmed.html"
py critic.py packet "BTCUSDT-hourly-channel-close-confirmed-cost-stress.html"
```

Now the **offline AI step** (section 7): paste `critic_prompt.md` and `critic_packet.json` into an AI chat, save the JSON reply as `critic_response.json` (UTF-8) in this folder. Then:

```
py critic.py validate "BTCUSDT-hourly-channel-close-confirmed-cost-stress.html" critic_response.json
py critic.py render   "BTCUSDT-hourly-channel-close-confirmed-cost-stress.html" critic_validated.json
py improve.py "BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic.html" critic_validated.json
py context_stats.py "BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic-improve.html" --data btc_1h.csv
start "" "BTCUSDT-hourly-channel-close-confirmed-cost-stress-critic-improve-context.html"
```

If a stage refuses to write because its output already exists, delete only that stage's output file and run it again. Never delete an input.

Re-running `improve.py` appends another line to `trials.jsonl` (trial number increments). That is intentional: it is the record of how many times you looked.

---

## 6. Stage by stage

### Stage 0: Engine run (not part of the post-processors)
Generates the base report. Record the exact engine command here before you submit: `<ENGINE COMMAND USED TO GENERATE THE BASE REPORT>`. The report must contain `const runs=[{...}]` in its last script. The post-processors parse it with `json.JSONDecoder().raw_decode`, never with a regex over the page.

### Stage 1: Integrity audit (`audit_report.py`)
Output on success: `<file>: audit passed (1 run)`. It asserts, with tolerances:
1. Final equity = capital + sum(closed net) + open net, within 0.01 USDT.
2. For every trade: gross − fees = net.
3. For every trade: gross = direction × (exit − entry) × qty.
4. No overlapping trades.
5. Daily Sharpe recomputed from the daily equity matches the report (√365 annualization).

It fails with a non-zero exit code and a message on any mismatch. Totals that include the open position (fees, gross) are shown as information, not asserted against closed-trade sums.

### Stage 2: Cost stress and execution realism (`cost_stress.py`)
- **Cost stress:** re-prices every closed trade at 0, 2, 5, 10, 20 bps per side. Slippage is already inside the fills and is not added again. The row for the configured fee must equal the report's closed net P&L (asserted).
- **Break-even fee:** `sum(gross) / sum(qty × (entry + exit)) × 10,000`.
- **Funding:** shown as "funding: not modeled" in red, never as 0.
- **Execution realism:** trades are classed Stop / Target / Other by realized move vs planned distance (0.75 threshold). Shows planned vs realized distance, realized payoff, break-even win rate, "realized R met plan %" (cost-adjusted).

### Stage 3: AI critic packet (`critic.py packet`)
Writes `critic_packet.json`: meta, metrics, cost stress, execution realism, statistics (bootstrap CI, t-stats, SD of R, trades needed), long/short, monthly, the engine's own review, allowed rule fields, forbidden fields, and a trial note. Every value is reachable by a dotted path, for example `statistics.net_expectancy_ci95[0]`.

Allowed rule fields (known at entry): `direction`, `range_pct`, `volume_ratio`, `entry_hour_utc`, `entry_dow`.
Forbidden (look-ahead): `mfe`, `mae`, `hold`, `R`, `net`, `gross`, `exit`, `exit_price`, `fees`.

### Stage 4: Validate and render (`critic.py validate`, `critic.py render`)
See section 7.

### Stage 5: Improvement test (`improve.py`)
1. **Freeze first:** writes `frozen_rule.json` (rule, SHA-256 of rule + data hash, timestamp, the pass-test text) **before** any result is computed. A different rule without `--new-trial` is refused.
2. **Measure:** baseline vs rule on closed trades: count, net P&L, expectancy per trade, profit factor, win %, max drawdown % (trade-by-trade equity from capital).
3. **Uncertainty:** paired bootstrap CI of `delta_expectancy = mean(net | kept) − mean(net | all)`, 20,000 resamples, seed 7.
4. **Stability:** the same comparison in the first and second half of the trades by entry time.
5. **Pre-registered verdict:**
   - PASS only if: delta > 0, CI lower bound > 0, kept ≥ 40% of trades, same sign in both halves, and a holdout report is supplied where delta > 0 with CI lower bound > 0.
   - FAIL if delta ≤ 0 on the main window (or on the holdout when supplied).
   - Otherwise INCONCLUSIVE.
   - Without `--holdout`, PASS is impossible, because the threshold may have been learned on the same window.
6. **Log:** one line in `trials.jsonl` per run.

Result for `range_pct > 0.922`: FAIL. Kept 39 of 70, net −569.98 vs −935.84 (looks better only because it trades less), expectancy per trade −14.61 vs −13.37, delta −1.25, CI [−51.21, +47.38]. First half −38.33 → −70.12, second half +11.59 → +32.96 (sign flips).

Optional holdout: run the same spec on other dates (for example 2024-12-01 to 2025-04-30 and 2025-12-01 onward) into new report files and pass them with `--holdout fileA.html fileB.html`.

### Stage 6: Context statistics (`context_stats.py`)
- Long vs Short table and monthly table (by UTC exit month).
- Buy and hold over the same first open to last close, same capital, 10 bps fee plus 5 bps slippage on entry and exit.
- Expectancy CIs and t-stats, trades needed line ("have 70, need 2319").
- **Random-entry Monte Carlo:** 1,000 runs of 70 random entries with random direction, same stop/target rule and costs. Labeled **approximate**: the CSV opens do not reproduce the engine's recorded fills on 70 of 70 trades, and the random-entry median (−2,834.90) and 95th percentile (−43.16) sit far below the strategy, so read the 88.5th-percentile rank as a sanity check, not evidence.

---

## 7. The AI critic loop (offline, validated)

There is no API key in this setup, so the AI sits in the loop through files.

**Step by step**
1. `py critic.py packet <cost-stress report>` creates `critic_packet.json`.
2. Open `critic_prompt.md` and `critic_packet.json`. Paste both into an AI chat (prompt first, packet below).
3. Copy only the JSON object the AI returns. Save it in this folder as `critic_response.json`, encoding UTF-8.
4. `py critic.py validate <report> critic_response.json` → prints `PASS` or every rejection reason, and writes `critic_validated.json`.
5. `py critic.py render <report> critic_validated.json` → writes the `...-critic.html` file with a green **validated** or red **rejected** badge.

**Required reply schema**
```
{"weaknesses":[{"claim":str,"evidence":[{"path":str,"value":number}],"severity":"high|medium|low"}],
 "proposals":[{"rule_dsl":str,"rationale":str,"evidence":[{"path":str,"value":number}],"expected_effect":str}],
 "verdict":{"label":"REJECT|INCONCLUSIVE|PROMISING","reason":str}}
```
Rule grammar: clauses joined by `AND`; `field op number` with `> >= < <= ==`, or `direction == "Long"`.

**The validator rejects (and lists all reasons) when:**
1. JSON is invalid, the schema is wrong, there are more than 3 proposals, or a severity/label is unknown.
2. An evidence path does not exist in the packet.
3. An evidence value differs from the packet by more than 0.5%.
4. A number written in claim, rationale, expected-effect or reason text matches no packet number within 0.5%.
5. A rule uses a field outside the allowed list (reported as a "look-ahead field" for the forbidden list) or breaks the grammar.
6. The verdict is PROMISING while the net-expectancy CI includes zero.

It also adds an in-sample preview per valid rule, labeled "NOT evidence", and a warning if a rule keeps fewer than 40% of trades.

**Guard test you can run:** change `1.92%` to `2.92%` in a claim in `critic_response.json` and re-run `validate`. It must print `unsupported number 2.92`. Change it back.

**Optional live mode:** `py critic.py auto <report>` calls the Anthropic API if `ANTHROPIC_API_KEY` is set and `CRITIC_MODEL` names a model; otherwise it prints the manual steps above. This path is not exercised by the tests (no network in tests).

The AI cannot see raw trades. It sees only the packet, so it cannot cherry-pick a rule from the trade list.

---

## 8. Reading the final report

Open `...-improve-context.html`. Below the original tabs (Overview, Equity, Calendar, Daily P&L, Time & day, Symbols & strategies, Distributions, Risk (R), Behavior, Trade log, Critic, Import) you will find, in file order: **AI critic**, **Before / After**, **Context statistics** (including the cost stress table), and **Execution realism**.

| Section | What to look at |
|---|---|
| AI critic | Green "validated" badge, REJECT verdict, 7 weaknesses each with evidence paths and values, the single proposal and its preview, the rule-based review, and the footer saying the critic is offline. |
| Before / After | Red FAIL badge, frozen rule and short hash, trial number, deltas, half-split table, skipped-trades line, "sealed test split not used". |
| Context statistics | Side table, monthly table, buy-and-hold comparison, CI table, "have 70, need 2319", Monte Carlo (approximate), cost stress with break-even fee. |
| Execution realism | Stop 1.50% planned vs 1.92% realized, target 3.00% vs 3.30%, payoff and break-even win rate. |

Note: the Before/After max drawdown (21.05% before) is computed on the trade-by-trade equity path; the report's own −21.85% uses the intraday equity path. Both are correct for their basis.

---

## 9. Tests and audits

Run tests from the project root and never run bare `py -m pytest` there (it collects every project in the folder, including `liquiditymap-ai`, and fails with dozens of collection errors).

```
py -m pytest autobacktest\tests -q
py -m pytest test_cost_stress.py test_critic.py test_improve.py test_context_stats.py -q
py autobacktest\tools\audit_report.py "<final report>.html"
```

Known counts: engine suite 103 passed, `test_cost_stress.py` 3, `test_critic.py` 11, `test_improve.py` 7. Hand-computed examples with the arithmetic in comments back each statistics test.

---

## 10. Troubleshooting (errors that actually occurred)

| Symptom | Cause | Fix |
|---|---|---|
| `Python was not found; run without arguments to install from the Microsoft Store` | The `python` command is the Store stub. | Use `py` and `py -m`. |
| `No module named 'tools'` / `can't open file ...\tools\audit_report.py` | Wrong folder, or the script is under `autobacktest\tools\`. | `cd` to the project root and run `py autobacktest\tools\audit_report.py ...`. |
| `audit failed: Invalid argument ...*.html` | A `*` wildcard was typed into the file name. | Use the exact file name. |
| `ModuleNotFoundError: No module named 'autobacktest'` in pytest | Tests were run from inside `autobacktest\`. | Run from the root: `py -m pytest autobacktest\tests -q`. |
| 48 collection errors | Bare `pytest` in the root collected every project. | Always name the tests path or files. |
| `git status` shows `?? autobacktest/` | The folder is untracked, so git cannot show changes inside it. | Compare file timestamps instead (PowerShell `Get-ChildItem ... LastWriteTime`). |
| `critic.py` says unsupported number | The AI text contains a number not in the packet. | Fix the reply (use packet numbers within 0.5%) and re-run `validate`. |

---

## 11. Limitations (read before citing any number)

1. **One asset, one window, 70 trades.** The packet's own power estimate calls for about 2,319 trades to detect a 0.1R expectancy.
2. **Funding is not modeled.** Perpetual-futures funding is a real cost or income for 49% of the bars the strategy was in the market.
3. **The AI critic is offline.** The validator checks numeric grounding, schema and look-ahead fields. It does not judge reasoning quality, and the reviewer sees only the packet.
4. **Trade-level bootstrap assumes independent trades.** Trades are serially correlated in practice, so the intervals are, if anything, optimistic.
5. **The tested threshold is not out-of-sample.** `0.922` came from the engine's own in-window analysis. No holdout was run, and the sealed test split was never used.
6. **Monte Carlo is approximate** (see stage 6). It does not reproduce the engine's recorded fills.
7. **The number of strategy variants tried is not recorded for the base strategy.** `trials.jsonl` only counts attempts made by `improve.py`.
8. **Reproducibility:** the base report's `git_sha` ends in "(local changes)". Commit, then regenerate the base report and rerun stages 2 to 6 before submitting a reproducibility claim.
9. **Architecture:** post-processors inject HTML into finished reports. This keeps the engine untouched, but a native engine implementation would be cleaner.
10. **Early engine edits:** one early attempt at stage 2 was allowed to edit the engine and regenerated the base report with a funding line, a `cost_stress` key and one extra review sentence in the `runs` JSON. From stage 2 (revised) onward, no engine files were edited; verify with file timestamps before stating "engine untouched".

---

## 12. Design decisions and why

- **Post-processors, not engine changes:** keeps the audited engine stable and every addition removable (removing the new section reproduces the input report byte for byte).
- **Audit before analysis:** nothing is interpreted until equity reconciles to the cent.
- **Costs first:** with a 2.64 bps break-even and a 10 bps configured fee, costs decide the outcome, so every later stage reports cost sensitivity.
- **R and USDT both:** R shows risk-normalized quality, USDT shows the account result. They are not interchangeable (realized payoff 1.41 in USDT, 1.46 in R).
- **Pre-registration:** the pass test is written to disk before results exist, so the verdict cannot be tuned after the fact.
- **Trial log:** a count of attempts is the input a deflated-Sharpe style correction needs.
- **AI behind a validator:** the AI proposes, the validator disposes. A fabricated number or a look-ahead field is rejected visibly.

---

## 13. Roadmap

1. Commit and regenerate the whole chain with a clean `git_sha`.
2. Run holdout reports and pass them to `improve.py --holdout`.
3. Calibrate the Monte Carlo against the engine's fills; report the mismatch.
4. Add funding data and a funding line with real numbers.
5. Add deflated Sharpe from `trials.jsonl`.
6. Extend to more assets and a multi-year window to reach thousands of trades.
7. Exercise `critic.py auto` with a live key and compare its output with the offline reviewer.

---

## 14. AI-assisted development disclosure

The code was written with an AI coding assistant (Codex, GPT Astra 6.2 Medium) from written specifications and acceptance tests prepared with another AI assistant (Claude). The offline critic reply in `critic_response.json` was written by Claude from `critic_packet.json` and validated by `critic.py`. Every stage was accepted only after its tests passed and its numbers were checked against an independent calculation.
