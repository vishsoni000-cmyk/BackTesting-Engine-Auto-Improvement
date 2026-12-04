# P02 execution and accounting audit

Static review of P01 at e94b388. Paths below are relative to the repository root.

File:line | Severity | Finding and one-line fix
--- | --- | ---
src/autobacktest/engine.py:77 | High | Custom strategies receive the entire sample. Validate causal strategies by comparing every historical signal against a replay ending at that close.
src/autobacktest/file_import.py:53 | Medium | Uploaded signals are aligned by timestamp alone. Require the producer to identify when each signal became available.
src/autobacktest/strategies.py:53 | Info | Both baseline EMAs use trailing data and period warm-up. Preserve warm-up and prefix invariance in regression fixtures.
src/autobacktest/rule_strategy.py:79 | Info | Session VWAP accumulates through the current bar, SMA/EMA/RSI use trailing closes, and crosses use a prior observation (lines 86–105). Keep these signals close-only.
src/autobacktest/rule_strategy.py:46 | Info | Resampling drops incomplete buckets but labels complete OHLCV at the bucket open. Expose the close availability time before joining aggregates to finer bars.
src/autobacktest/rule_strategy.py:73 | Info | Previous-period extrema map only complete prior groups, and rolling extrema exclude the current candle (line 62). Preserve both boundaries.
src/autobacktest/structure_brief.py:209 | Info | A pivot at i−2 becomes known at close i after two right-hand bars (lines 67–71). Record pivot time and confirmation time separately.
src/autobacktest/structure_brief.py:234 | Info | The FVG uses candles i−2 through i after all source bars for i have replayed. Keep the order created at line 254 eligible only from the next decision bucket.
src/autobacktest/engine.py:97 | Info | The prior close target trades at the actual next open including any gap, then adverse slippage applies. Retain a gap fixture in both directions.
src/autobacktest/rule_strategy.py:197 | Medium | Described stops and targets trigger on close and exit next open, so intrabar touches can pass without an exit. Label them as close-triggered exits.
src/autobacktest/engine.py:103 | Info | Entry sizing reserves the buy fee and exhausts cash, while sale proceeds deduct one fee (line 121). Reconcile both fills against final cash without deducting ledger fees again.
src/autobacktest/rule_strategy.py:179 | Medium | The strategy duplicates the engine's slipped entry for risk calculations without a second debit. Supply the actual engine fill to risk rules to prevent pricing drift.
src/autobacktest/file_import.py:103 | Info | Recorded fills debit supplied buy fees and credit sales net of supplied sell fees. Keep recorded execution prices and fees authoritative.
src/autobacktest/structure_brief.py:169 | Medium | Resting entries require trade-through and fill at the limit even on a better opening gap. Document the strict-touch and no-improvement assumptions.
src/autobacktest/structure_brief.py:188 | Info | Stops gap to the worse of open and stop, then incur adverse slippage. Preserve that rule for both directions and charge the fill fee once (lines 133–146).
src/autobacktest/structure_brief.py:187 | High | For an existing position a later stop touch overrides a resting target already marketable at the open. Process opening events first, then apply stop-first to unresolved intrabar touches.
src/autobacktest/structure_brief.py:200 | Info | Favorable exits are suppressed on the entry source bar, then partial and final targets fill at their levels. Document the source-bar granularity and target touch convention.
src/autobacktest/engine.py:142 | Info | Spot equity equals cash plus quantity at close, including open P&L. Expose realized net P&L separately using paired fill notionals and both fees.
src/autobacktest/structure_brief.py:144 | Medium | The realized series records gross gains on each exit, while balance includes fees and closed trades report net (line 150). Expose fee cash flows by bar to reconcile partial exits.
src/autobacktest/structure_brief.py:258 | Medium | Structural balance holds synthetic collateral plus settled P&L, and equity adds signed open P&L. Label collateral explicitly when comparing it with spot cash.
src/autobacktest/structure_brief.py:257 | Medium | Forced liquidation uses the final close but records the last source bar's opening timestamp (lines 135 and 165). Timestamp that fill at the source bar close.
src/autobacktest/structure_brief.py:260 | Medium | Close-valued structural equity is indexed at decision-bar opens, potentially before fills contributing to it. Timestamp portfolio marks at close in both replay paths (engine.py lines 134–142).
README.md:99 | Medium | Scope the spot-only and all-cash claims to BacktestEngine and describe structural synthetic long/short sizing and partial exits (structure_brief.py lines 175 and 203).
README.md:103 | Medium | Scope final-close marking to the spot engine and disclose structural end-of-sample liquidation with fees and slippage (structure_brief.py line 257).
README.md:13 | Low | Identify which replay returns cash and quantity in the equity curve. Structural replay exports timestamp and equity only (structure_brief.py line 260).

## Incorrect assumptions in the plan

File:line | Severity | One-line correction
--- | --- | ---
CONTEXT.md:1 | Low | Map the planned package layout to the current flat modules before assigning execution or indicator changes.
CONTEXT.md:5 | Medium | Scope stop-first to structural replay where the order of touches is unknown. Spot rule exits observe closes and submit a next-open market exit.
CONTEXT.md:5 | Medium | Treat immutable results as a goal. BacktestResult is frozen but exposes mutable DataFrames and a journal dictionary (engine.py lines 16–26).
