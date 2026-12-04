# Labels and probability evaluation

## 7. Label each candidate

`labels.py` freezes ATR and side at decision time and starts reading at the next candle. An upper level of 102 with ATR 2 needs a high of at least 102.2. A high of 102.3 and close of 101.8 establish a sweep and reclaim. A subsequent low of 99 meets the inward target. If the same later candle also reaches the outward stop at 104, the conservative result is continuation. The logic mirrors signs for a lower level. An unswept level has no conditional reversal label. Rows with missing future bars are excluded. The maximum four-hour label window is retained for purging, even for outcomes that resolve sooner.

## 8. Fit, calibrate and test

`modeling.py` trains one LightGBM model on all sweep labels and one on swept rows with an observed reversal outcome. Isotonic regression maps raw scores to empirical frequencies on a later calibration block. Each held-out block follows that calibration period. No training or calibration label may approach the next block more closely than the additional four-hour embargo. All candidates sharing a timestamp stay together across symbols and timeframes.

Example: if a training label ends at 10:00 UTC, calibration can first use a decision after 14:00 UTC. A calibrated sweep probability of 0.7 and conditional reversal probability of 0.4 imply a joint probability of 0.28. The joint Brier loss on a realized sweep-and-reversal is (1 − 0.28)² = 0.5184.

The funding rule groups observations by funding z-score and assigns the earlier calibration frequency. The random-level baseline transplants signed ATR distance to another decision in the same market, timeframe and volatility regime. Compare its Brier loss to the full model only on those same matched pool rows. The ablations run on identical candidates; each omitted layer also removes its contribution to the shared confluence count. Indicators and candidate selection themselves still reflect the candidate universe. These tests estimate incremental predictive information conditional on that universe. H1/H2 rates and sample counts are in hypotheses.csv. Rows are correlated across nearby levels, so raw counts do not represent independent observations.

Run `python labels.py` and `python modeling.py`. The saved model comes from an out-of-sample fold. The reliability table records mean predicted and observed frequencies, bin counts, model and fold. Review option coverage before interpreting the options ablation. A flat ablation on a period without historical options cannot establish H3.
