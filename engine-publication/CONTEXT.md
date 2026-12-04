PROJECT: autobacktest, a crypto backtesting engine plus an improvement critic. Python 3.11, src/autobacktest/ with data, execution, portfolio, strategy, analytics, validation, experiments, critic, reporting, ui, tests, audit.

GOALS: (1) trustworthy numbers: realistic execution, no lookahead, true out-of-sample. (2) a critic that diagnoses, proposes a testable change, tests it under controls and accepts it only through gates. Not an LLM wrapper; an LLM may only phrase findings, never invent numbers.

RULES: deterministic, fixed seeds. Exactly one component owns each cost. Stop fills first when stop and target share a bar. The holdout is read only through final_exam(), which logs every access. Never tune on the holdout. Fewer than 100 trades means inconclusive. Results are immutable; every run is logged in the trial registry.

OUTPUT RULES: return only new or changed files, complete. No recap. Notes at most 5 lines. Write tests with the code. I run pytest myself, so do not simulate results. If something is ambiguous, pick the safe default and state it in one line instead of asking.

STATE: P01 publication baseline completed from 2437654. Locked editable installation, pytest with engine/execution coverage gate, and Streamlit startup verified on a fresh clone. P02 source audit completed against e94b388 in AUDIT.md. P03 no-lookahead suite completed. P04 structural replay timing fix completed.
P03 results: 19 passed, 2 failed. Full CI suite: 124 passed, 2 failed; engine coverage 93.41%.
P04 resolved both bullish and bearish truncation failures by recording the end-of-sample exit at the close of the last source bar used in replay. Both prefixes now match the full replay's single pre-cut fill.
P04 no-lookahead results: 21 passed (8 truncation, 8 randomized future, 1 resampling, 4 swing/FVG confirmation). Full CI suite: 126 passed, 44 pandas deprecation warnings; engine coverage 93.41% (85% required). Ruff and compilation passed.
P05 implemented resting orders, gap and bracket priority, and minute replay. Local full suite 139 passed, 44 pandas warnings, engine/execution coverage 92.31%.
P06 implemented configurable 5-10% source-bar participation with carried fills in spot and structural replay. Execution owns maker/taker fees and fixed or half-spread, range and square-root size/ADV slippage. Journals record the effective model and reconcile partial fills. Existing fixed-bps callers retain uncapped execution.
P06 release checks passed on Python 3.12.13 with locked dependencies. Ruff and compilation passed. Full suite including audit: 151 passed, 48 pandas deprecation warnings, 93.60% engine/execution coverage (85% required). Windows pytest temporary directories used inherited workspace permissions.
P05 account usage checkpoint from local session telemetry: 80% weekly remaining. Next module P07.
