# Audit of the official benchmark

## What the notebook does

1. **Features (53).** 20 returns, 20 signed volumes, turnover. For h in {3, 5, 10, 15, 20}: the mean of the
   last h returns, and its average over the allocations present on the same date. The 20-day standard
   deviation, and its average over the date.
2. **Economic reading.** Own averages carry trend or reversal at several horizons. Date averages carry the
   common move of all allocations. Volatility tells how much noise surrounds the signal.
3. **Ridge.** `alpha=1`, missing values set to 0, fitted on all rows. No cross-validation is reported.
4. **LightGBM.** Squared error on the raw return, 500 trees, depth 3, learning rate 0.01. The prediction is
   the sign of the output.
5. **Validation.** 8 shuffled folds over the unique dates. **Submission:** refit on all rows, `score > 0`.

## Reproduction

Official folds: 51.95 52.45 52.18 52.10 51.97 52.48 52.45 52.17 (mean 52.22%).
Ours: the same eight values, with LightGBM 4.7.0 and 8 threads.
The public score is reproduced too: 0.50794 for our file, 0.5079 published (see `results/SUBMISSIONS.md`).

## Points of attention

| Point | Assessment |
|---|---|
| Grouping folds by date | Correct and necessary: splitting rows adds a spurious 0.41 pt. |
| `GROUP` unused | Four families with distinct correlation structure are ignored. |
| Date averages | Use returns known at prediction time, hence no target leakage. They do assume that all allocations are observed before any is traded, and their meaning changes with the universe (65 to 276 allocations). |
| Squared error on heavy tails | The excess kurtosis of the target is 7.7. Volatile days and allocations dominate the fit although accuracy weights every row equally. Scaling the target by trailing volatility is a natural test. |
| Error bar "+- 0.20" | Standard deviation across folds, neither a standard error nor a confidence interval. The date-clustered standard error is 0.16 pt, and 0.25 pt when clustering by half-year. |
| Ridge on unscaled features | Returns are near 0.003 and volumes near 1.5. One penalty for both shrinks returns far more. |
| Missing values as 0 (ridge) | Hides the structure of `SIGNED_VOLUME_1`. LightGBM handles missing values natively. |
| Submission column name | The notebook writes `target`, the sample file uses `prediction`. We follow the sample file. |
| No simple reference | The one-line momentum rule, absent from the notebook, already reaches 51.89%. |

## Why 52.22% locally and 50.79% on the leaderboard?

Three explanations were tested.

- **Window overlap between shuffled dates:** +0.08 pt, not significant.
- **Non-stationarity:** training on the past only gives 51.57%. This accounts for about 0.6 pt.
- **Noise of a 120-date test:** with a true accuracy near 51.6%, the standard deviation is 0.65 pt and a
  score of 50.79% or less occurs about 11% of the time. With 60 dates, about 19%. The exact score is a
  fraction of 15,935 rows or of all 31,870, so the public part is probably one half of the test.

The gap is compatible with the last two combined. It is not proof of a defect in the benchmark.
