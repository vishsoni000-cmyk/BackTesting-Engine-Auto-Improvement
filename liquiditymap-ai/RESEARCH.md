# Worked examples and verification

Steps 1 and 2 are in BUILD.md. The examples below use small round numbers to illustrate the code. The calibration results are from observed exchange data.

## 3. Reconstruct and validate liquidation pools

The ledger first wipes positions crossed by the candle, then attributes the remaining open-interest change to new or closed positions. For example, if OI falls from 1,000 coins to 800 while 200 modelled coins are wiped, the residual is −200 + 200 = 0. No additional closing or opening is needed. A 100× isolated long opened at 100 with 0.5% maintenance margin has an estimated liquidation level of 99.50. The map bins surviving lots by liquidation price and smooths the bin masses to find peaks.

Run `python calibrate.py` and `python -m pytest tests/test_reconstruct.py`. The grid tests 54 combinations per market. It warms the ledger for three days, fits on November 1 from 00:00 to 12:00 UTC, and evaluates on 12:00 to 24:00 UTC. Covered zero-event hours count. Missing days do not. The top-decile metric in this holdout uses two hours per side. BTC returned 0.763 long and 0.481 short rank correlations, with 2/2 and 1/2 top hours detected. ETH returned 0.696 and 0.676 with 2/2 detected on both sides. See the full grids and JSON reports in results. A single day cannot establish stability.

## 4. Track structural levels

`structure.py` updates its state after each execution candle. In a high sequence of 1, 2, 3, 4, 5, 10, 5, 4, 3, 2, 1, the high at 10 becomes a three-bar fractal at the ninth observation and a five-bar fractal at the eleventh. It remains one pivot. A second confirmed high at 10.10 joins it when ATR is 1, producing an equal-high level at 10.05. Touches and stacked pivots increase its score, and age reduces it. Three-candle gaps remain active to the far edge. Calendar highs and lows use completed UTC periods. Session windows are fixed UTC approximations, with overlapping sessions tracked independently.

## 5. Estimate options walls

`options_layer.py` sums call and put OI by strike and ranks their combined OI. With spot 100, gamma 0.02, and call/put OI of 10 and 2 at the same strike, signed GEX is (10 − 2) × 0.02 × 100² × 0.01 = 16. The sign assumes positive call and negative put exposure. Actual dealer inventory is unobserved. For the flip estimate the code holds IV and time to expiry fixed and reprices gamma over ±30% of spot. An absent crossing gives a missing flip. Max pain minimizes aggregate intrinsic payout across the included expiries.

## 6. Build candidate features

`features.py` replays the calibrated ledger and structural detector in time order. It adds only completed context bars and options snapshots available by the decision time. An ATR of 2 puts a level at 103 exactly 1.5 ATR above a close of 100. Another layer at 103.5 lies within the 0.6-unit confluence radius. The feature row keeps the candidate's side and level, distances to nearby pools, OI-normalized mass, funding and OI z-scores, basis, taker flow, depth imbalance and context. Missing historical depth or options stays missing. The first model candidate follows the map calibration day. Run `python -m ingest.positioning` before `python features.py`. The geometry and availability tests run with `python -m pytest tests/test_layers.py`.
