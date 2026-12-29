# Trust or short? Measuring a weak signal in anonymised asset allocations

*December 2026.*

## Abstract

We predict the sign of the next-day return of 278 systematic allocations (527,073 rows, 2,522 dates). The
official LightGBM benchmark is reproduced exactly: 52.22% in cross-validation, 50.79% on the public
leaderboard. Most of its edge is one-day momentum: repeating the last sign scores 51.89%. None of seven
pre-registered changes to the benchmark is significant alone after correction for multiple tests. An equal-weight ensemble of
three models with smoothed per-allocation history reaches 52.50% on purged folds, 0.41 pt above the benchmark
(95% CI 0.25 to 0.56), and 51.79% in walk-forward, 0.32 pt above it (0.14 to 0.50). Both sets of dates had been
seen before this final run, so these intervals are optimistic. Block folds also train on later dates, so only the walk-forward
figure is a prospective estimate. Five inputs in a logistic regression already
reach 52.39% on purged folds. With a one-day execution delay, momentum vanishes and this small model loses two
thirds of its gross return in walk-forward. Charged 2 bp per unit traded, a slower version of it loses money. Only the stable
drift of slow allocations might pay for its trading, and the evidence is weak.

## 1. Problem

Each row gives 20 past returns, 20 signed volumes, the median turnover and the group of an allocation on an
anonymised date. The metric is accuracy on the sign of the next return. See
[context](../docs/CHALLENGE_CONTEXT.md) and [data dictionary](../docs/DATA_DICTIONARY.md).

## 2. Data

Three facts drive the study.

- **Rows are not independent.** The date explains 6.6% of the target variance. The design effect is 5 to 7.
- **Tails are heavy.** Excess kurtosis is 7.7, and 1.9 after scaling by trailing volatility.
- **The edge is not stationary.** Momentum scores 53 to 56% in the oldest half-years, 50 to 52% later.

![Regimes](figures/04_regimes.png)

## 3. Validation

99% of training dates have their next trading day in the sample, recognisable from shared history. We use this
order only to build folds. Selection uses 8 contiguous blocks (2,515 dates, 525,974 rows), with a 20-day purge and the
removal of training dates whose windows overlap the block at shifts of 1 to 15 days (shifts of 16 to 19, sharing 1 to 4 days, are not
checked). Blocks train on dates on both sides, so the allocation history of a validation row can use later targets: block scores
are retrospective. Confirmation uses a 5-fold expanding walk-forward
over the last 60% of the dates (1,509 dates, 393,866 rows). At short shifts, test windows overlap the training set in neither
direction more than chance. Inference is paired and clustered by date, with Holm correction. Details are in the
[protocol](../docs/VALIDATION_PROTOCOL.md).

## 4. Pre-registered studies

Hypotheses and decision rules were [written first](../docs/PREREGISTRATION.md).

| Change to the benchmark (purged blocks) | Difference, pt | p | Holm p |
|---|---|---|---|
| Volatility-scaled target | +0.16 | 0.02 | 0.11 |
| Log-loss on the sign | +0.13 | 0.09 | 0.47 |
| Allocation history (smoothed past target) | +0.11 | 0.02 | 0.11 |
| Weekday proxy | +0.03 | 0.40 | 1.00 |
| Group context | −0.01 | 0.79 | 1.00 |
| Volatility-scaled inputs | −0.02 | 0.81 | 1.00 |
| No signed volumes | −0.06 | 0.20 | 0.79 |

No change is significant alone. Our first run said otherwise: the allocation history gained 0.20 pt (Holm p 0.03). Two
flaws inflated it, an incomplete purge and an encoding that let training rows see their own target. The table
shows the corrected run. The history was kept in the later studies because of that first result.

On top of the history, the drift does the work: alone it matches the full history (+0.01 pt), while persistence alone is
0.14 pt worse (Holm p 0.02). Complete recipes based on a ridge, a logistic regression or a random forest score 0.07 to 0.12 pt
above the boosted trees, without significance. They also change the inputs or the target, so they do not isolate the model family.

## 5. Final model

The mean of three scores, each divided by its standard deviation over the block (a batch
step: early days of a block depend on the predictions, never the labels, of later days): LightGBM on the return, LightGBM on the
sign, logistic regression on volatility-scaled inputs. All three use the allocation history. Weights are equal and tree parameters official.

| | Purged blocks | Walk-forward |
|---|---|---|
| One-day momentum | 51.89% | 51.42% |
| Official benchmark | 52.09% | 51.47% |
| Benchmark + history | 52.21% | 51.64% |
| Log-loss trees + history | 52.38% | 51.65% |
| Logistic + history | 52.33% | 51.72% |
| **Ensemble** | **52.50%** | **51.79%** |
| Ensemble − benchmark | +0.41 [0.25, 0.56] | +0.32 [0.14, 0.50] |

Holm p-values are below 0.001 and equal to 0.002. Clustering by half-year leaves both differences significant.
Swapping the two recent segments, whose order is uncertain, gives +0.30 [0.10, 0.49].

## 6. Robustness

- **Seeds.** Over five seeds for the encoding and the trees, the gain over the benchmark stays between 0.38 and 0.42 pt on
  blocks, and between 0.32 and 0.36 pt in walk-forward.
- **Scaling.** Dividing the scores by the standard deviation of the previous fold, as a live system would, changes 1% of the
  signs and costs 0.01 to 0.03 pt.
- **Confidence.** Accuracy rises from 50.6% in the lowest decile of |score| to 55.1% in the highest.
- **Turnover.** 53.2% in the top quintile, 51.2 to 51.7% elsewhere.
- **Groups.** In walk-forward, group 3 is weaker (50.7%, against 52.1 to 52.3%). Its one-day persistence is close to zero (rank
  correlation 0.01, against 0.06 elsewhere), so momentum has nothing to exploit there. Fitting the
  logistic member separately in each group, or adding group interactions, does not help (study F).
- **Decay.** Group 3 once had the effect too. The 65 allocations present from the start, all in group 3, scored 53 to 56% with momentum
  in the first six half-years and 49.0% on average in the last eight. Allocations added later also started high (54 to 56%) and
  average 52.0% over the same eight. Inside the longest segment, where the order is certain, momentum loses 0.6 pt per year, on all
  allocations (permutation p 0.001) as on the 65 oldest (p 0.005).
- **Calibration.** Probabilities scaled on earlier folds have the right spread (recalibration slope 0.99) but are 0.3 to 0.9 pt
  too high in every decile, since positive days became rarer. The information is thin: log-loss 0.6922 against 0.6931
  for the past base rate.
- **Placebo.** With the target sign flipped at random per date, the full pipeline falls back to
  49.99% on average over ten runs (standard error 0.03). Under this perturbation, no leak of the target is found. Past returns are not flipped, so this test says
  nothing about overlapping windows. The purge handles those.
- **Reality check.** Over the 50 distinct scores of studies A to J, the bootstrap threshold for the largest t-statistic is 2.9.
  The ensemble reaches 5.2. Picking the best of these 50 fixed scores does not explain the gain. The
  check cannot account for candidates invented after seeing earlier results, nor for the reuse of the same dates.
- **Second implementation.** The [specification](../docs/SPECIFICATION.md) was coded again from scratch, with no shared
  code. Segments, scored rows and benchmark accuracies are identical. The ensemble gains 0.38 pt on blocks and
  0.34 pt in walk-forward, against 0.41 and 0.32. Only the random split of the encoding differs.

![Reliability](figures/10_calibration.png)

![Decay by age](figures/14_decay.png)

### How small can the model be?

| Logistic regression, purged blocks | Accuracy | vs benchmark | vs ensemble |
|---|---|---|---|
| Two inputs: scaled last return, allocation drift | 52.29% | +0.19 (Holm p 0.12) | −0.21 (0.04) |
| Five inputs: the same, scaled mean returns of days 2 to 5 and 6 to 20, date mean of the last return | 52.39% | +0.30 (0.04) | −0.11 (0.18) |

Five readable inputs beat the 53-feature benchmark and recover about three quarters of the gain of the ensemble. In the
two-input model, yesterday's move and the drift weigh about the same.

The small model also needs less data. Trained on 10% of the days, it scores 51.94%, against 51.11% for the benchmark.
Its curve flattens after half of the days (52.37%, then 52.39%), while the benchmark is still rising (51.90%, then
52.09%). More history of the same kind would probably narrow the gap. The benchmark has no drift input, so this compares two
recipes, not only two sizes.

![Learning curve](figures/13_learning_curve.png)

### What is the drift?

It is a stable property. The drifts measured on two different blocks have a mean correlation of 0.40, against 0.00
on average when labels are permuted within groups (95th percentile 0.03). It is concentrated in fast allocations: among the
eight with a daily turnover above 1, the share of positive days goes from 39% to 66%. Trading costs, which the data do not include, would hit exactly
these allocations hardest.

![Drift and turnover](figures/12_drift_turnover.png)

The shrinkage constant of 500 was a guess. Empirical Bayes suggests about 270, and using it changes nothing
(−0.00 pt, study H), since most allocations have about 2,000 rows.

### Would it survive execution?

Gross of costs, walk-forward. The return is per position and per day, the Sharpe ratio is that of a volatility-scaled book.

| Walk-forward | Accuracy | Gross return, bp | Gross Sharpe |
|---|---|---|---|
| Repeat yesterday's sign | 51.42% | 1.19 ± 0.15 | 3.9 |
| Ensemble | 51.79% | 1.33 ± 0.15 | 4.4 |
| Five inputs | 51.68% | 1.29 ± 0.15 | 4.3 |
| Repeat the sign of the day before yesterday | 49.81% | 0.04 ± 0.15 | 0.3 |
| Five inputs, one-day delay | 50.97% | 0.43 ± 0.13 | 1.8 |
| The same, without drift | 50.65% | 0.26 ± 0.15 | 1.0 |
| Drift only | 50.88% | 0.36 ± 0.10 | 2.2 |

Hiding the last day removes momentum entirely and two thirds of the gross return of the small model. What remains comes largely
from the drift, which sits in the allocations that trade the most. One-day persistence that vanishes after one day is what stale
closing prices would produce, although slow execution of large orders would look the same. None of this is evidence of
a tradable strategy.

### Can it pay for its trading?

Study K charges every position with the units it trades: the daily turnover of the allocation, plus the change of the position. The
position of the day before is recomputed from the older lags of the same row, so the inferred order of dates is not used. Walk-forward,
mean over allocations, one unit of gross exposure per allocation.

| Strategy | Gross, bp a day | Units traded | Break-even cost, bp per unit | Net at 2 bp |
|---|---|---|---|---|
| Repeat the last sign | 1.34 | 1.07 | 1.3 [0.9, 1.6] | −0.80 ± 0.17 |
| Five-input forecast | 1.48 | 0.94 | 1.6 [1.2, 1.9] | −0.40 ± 0.17 |
| Smoothed forecast, cost filter | 0.94 | 0.44 | 2.1 [1.5, 2.7] | +0.05 ± 0.14 |
| Repeat the last sign, one day late | 0.09 | 1.07 | 0.1 [−0.2, 0.4] | −2.05 ± 0.16 |
| Five-input forecast, one day late | 0.53 | 0.44 | 1.2 [0.6, 1.8] | −0.34 ± 0.13 |
| **Smoothed, cost filter, one day late** (primary test) | 0.32 | 0.23 | 1.4 [0.4, 2.4] | −0.14 ± 0.12 |
| Drift, cost filter (same with a delay) | 0.34 | 0.07 | 4.7 [1.9, 7.4] | +0.20 ± 0.10 |

![Break-even costs](figures/15_break_even.png)

The primary test, set in advance, fails: with a one-day delay and 2 bp per unit, the smoothed forecast loses 0.14 bp a day (one-sided p 0.88).
Momentum flips too often, and its gross return is gone after a day.

The drift behaves differently. It needs no speed, and 60% of the allocations have a median turnover below 2% a day. Its net return is
+0.20 ± 0.10 bp a day (Sharpe ratio 0.8). It is positive in the five folds and the four groups, beats all 1,000 permutations of the drifts within groups, and
is not explained by holding every allocation long (alpha 0.19 bp, t 2.0). Four reasons not to call it profitable:

- it was the best of ten strategies seen, so a t-statistic of 2 is not significant;
- it falls to 1.6 when errors are grouped by runs of 20 days, since positions persist;
- more than half of the gain comes from one fold;
- the data give a *median* turnover, which hides occasional rebalancing. With turnover floored at 0.1 or 0.2, the net return falls to 0.09 and 0.01 bp.

Netting trades between allocations would help. Financing and borrowing costs would hurt. Neither can be measured here.

### What can the leaderboard show?

Resampling walk-forward dates gives the score of the ensemble a standard deviation of 0.66 pt on 120 dates and 0.93 pt on 60.
The difference with the benchmark on the same dates is less noisy: 0.33 and 0.46 pt.
The ensemble, better by 0.32 pt on average, would score below the benchmark in 17% of 120-date samples and 24% of 60-date
samples. Its public score is 50.93%, against 50.79% for the benchmark: compatible with the local estimate (10% of 120-date
samples and 17% of 60-date samples are as low) and far too noisy to confirm it. If the true gain were the observed 0.32 pt, confirming
it with 80% power would take about 980 new dates. At half that gain it would take about 3,900, and at the lower bound of the
interval about 5,100. The observed gain was selected, so the larger figures are more prudent.

## 7. Negative results

- Ten-factor lead-lag across allocations: 51.3 to 51.4% alone, no significant gain in the ensemble.
- Refined lead-lag members (factors by group, two lags, residual target): +0.04 to +0.12 pt in the ensemble, best Holm p
  0.08. Lead-lag is positive in all five versions added to an ensemble, never significant. These versions share the same dates and the same ensemble, so they are
  not five confirmations: a lead for new data, not a result.
- Last ideas (study L): momentum conditioned on volume, moves split between the allocation and its peers, a member of shallow trees, and all of
  them with the lead-lag: between −0.05 and +0.08 pt, Holm p of 0.90 or more. The search for accuracy stopped there, as decided in advance.
- Persistence measured inside the 20-day window, per allocation or per group, to adapt to the decay: −0.01 pt. Twenty days are
  too few to see a change of regime.
- One regression per allocation on its own last five returns: worse than pooling.
- Subsampled trees over five seeds, a small neural network, and all additions together: at most +0.10 pt, Holm p
  of 0.38 or more.
- Weighting dates equally: 0.16 pt worse (Holm p 0.04). Weighting by move size, turnover interactions, market state
  and hierarchical drift: between −0.04 and +0.01 pt.
- Logistic regression per group, group interactions, empirical Bayes shrinkage, drift of neighbours in turnover: between −0.08
  and 0.00 pt.

![Every variant tried](figures/11_all_variants.png)

## 8. Limitations

1. The ensemble became a finalist through two errors. It was tested outside its Holm family, where its corrected
   p-value was 0.086, and its history input had been kept on an inflated gain. Reviews found both. The corrected run scores
   the same finalists on periods already seen. Only new data can confirm the gain.
2. The walk-forward folds come from a few regimes, and the order between segments is inferred.
3. The public score covers few dates. Even a paired difference has a standard deviation of 0.33 to 0.46 pt and cannot confirm
   a 0.3 pt improvement.
4. Scores are standardised with the predictions of the evaluated block. No label is used, and scaling on past
   scores changes little, but the submitted file relies on it.

## 9. Conclusion

Two ingredients carry most of the signal: yesterday's move, which has weakened and does not survive a one-day delay, and the
stable drift of the allocations. The drift is largest in fast allocations, where costs are highest, but only slow ones could pay for their trading. Pooling three models adds about 0.1 pt to the best of them. The largest lesson is about measurement: independent rows, a
lucky leaderboard, an incomplete purge or an uncorrected test would each have suggested a stronger result. Two of these happened to us.

## References

- Cameron, A. C. and Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Lo, A. and MacKinlay, A. C. (1990). When are contrarian profits due to stock market overreaction? *Review of Financial Studies*.
