# Pre-registration of the feature and model study

Written on 2026-12-14, before any of the runs below. Later additions are dated at the end.

**Selection protocol:** 8 contiguous folds, 20-day purge. **Reference:** official LightGBM with its 53
features and unchanged hyper-parameters (52.14%).

**Decision rule.** A change is kept when the paired difference with its parent model has a 95% interval
(clustered by date) above 0, after Holm correction within its study. Otherwise the simpler model stays.
Finalists, at most three, are then scored once in walk-forward. A finalist is accepted when its
walk-forward difference with the benchmark is positive. No choice is made from the public score.

| Id | Hypothesis | Change | Why it could work | Why it could fail |
|---|---|---|---|---|
| H1 | Squared error is dominated by volatile rows, accuracy is not | Target divided by trailing 20-day volatility, same model | Excess kurtosis falls from 7.7 to 1.9 | Large moves may carry most of the signal |
| H2 | The sign is more informative for accuracy than the size | Binary log-loss, same trees | Directly targets the class | Discards information |
| H3 | Inputs are comparable across allocations once scaled | Returns divided by trailing volatility | One split means the same thing for every allocation | Trees can already use volatility |
| H4 | Allocations react late to their group | Group mean of recent returns, own return minus group mean | Correlation is 0.21 within groups, 0.03 between | Already in the own return |
| H5 | The weekday matters | Indicator of complete `SIGNED_VOLUME_1` | 52.0% positive against 50.4%, found post hoc | Chance |
| H6 | Signed volumes are noise | Remove the 20 volume columns | Correlations near 0 | Interactions with returns |
| H7 | Allocations differ persistently | Allocation mean of past returns and lag-1 product, fitted in the training fold only | Mean reversion and drift differ by style | Non-stationarity |

## Addition, 2026-12-14, after study A and before study B

Study A keeps H7 only. Study B starts from H7 and asks:

- **B1-B3.** Does adding H1, H2 or H4, the three positive but inconclusive changes, improve on H7 alone?
- **B4.** Which half of H7 matters, drift or persistence?
- **B5-B7.** Do a standardised ridge, a logistic regression and a random forest reach the same score on the
  same features?
- **B8.** Does the plain average of the standardised scores of H7 with squared error, H7 with log-loss and the
  logistic regression beat H7? The weights are fixed and equal.

H7 is estimated on blocks located before and after the validated one. Walk-forward is therefore the
decisive check for it.

## Finalists, 2026-12-14, before the walk-forward run

Scored once, compared with the benchmark: `h7` (kept in study A), `ensemble` (B8, the only gain over H7 in
study B), `logistic` (B6, the simplest model at the same level). Expected failure: H7 loses its edge,
because allocation drifts estimated on the past may not persist.

## Addition, 2026-12-14, after the walk-forward run and before study C

The walk-forward differences of the finalists are positive but their intervals include 0. Study C tests one
more economic idea on purged blocks, with fixed settings and no search:

- **C1. Cross-allocation lead-lag.** Yesterday's common moves predict today's return of allocations that react
  late. Ten principal components of the volatility-scaled `RET_1` cross-section, then one ridge per
  allocation. All fitted in the training fold.
- **C2. Allocation-specific memory.** One ridge per allocation on its own five last scaled returns.
- **C3 and C4.** Adding C1, then C1 and C2, to the ensemble with equal weights.

If C3 or C4 beats the ensemble under the same rule, it is scored in walk-forward. That would be a second look
at this period, and will be reported as such.

## Corrections, 2026-12-15, after a code review

1. **B8 was promoted by mistake.** It was tested outside the Holm family of study B. Corrected, its p-value is
   0.086: by our own rule it should not have been a finalist. It is treated as exploratory from here on.
2. B5 to B7 also changed the inputs or the target. They compare complete recipes, not model families alone.
3. H7 is a smoothed encoding of the past *target*, not of past returns as first written.
4. Accepting a finalist on the sign of its walk-forward difference is too lenient. Intervals are reported.
5. Fixed in code: purge across segments, encoding of training rows from other dates only, neutral value for
   unseen allocations, guard in walk-forward, pooled accuracy in the registry table.

The corrected run (`scripts/run_corrected.py`) re-scores the same finalists with one Holm family per protocol.
It is **not a fresh test**: the finalists and the walk-forward period had already been seen.

## Addition, 2026-12-15, before study D (purged blocks only)

Parent: corrected ensemble. Fixed settings, no search, one Holm family of four.
D1: trees with row and column subsampling, five seeds averaged. D2: D1 plus cross-allocation lead-lag as a
fourth equal member. D3: ensemble plus a small neural network (one layer of 32 units, strong penalty).
D4: D2 plus the network. Walk-forward is used only if one of them is significant.

## Addition, 2026-12-14 (late), before study E (purged blocks only)

Parent: corrected ensemble. One change is applied to all three members. Fixed settings, one Holm family of five.

- **E1. Equal weight per date.** Rows of one date share a shock, and recent dates hold four times more rows.
  Each row gets weight 1/(rows of its date).
- **E2. Weight by move size.** The sign of a tiny move is close to noise. Weight = |scaled target|, clipped at 3.
- **E3. Momentum by turnover.** Persistence may depend on how fast an allocation trades. Adds the rank of
  turnover in the date and its products with the scaled 1-day and 5-day returns. This idea comes from a slice
  of the walk-forward results, so it is exploratory.
- **E4. Market state.** Mean, dispersion and share of positive scaled returns over the date.
- **E5. Hierarchical drift.** Shrink the drift of an allocation towards its group rather than towards 0.

Recency weighting was considered and dropped: it would use the inferred order of dates for modelling, which the
protocol reserves for building folds.

## Addition, 2026-12-14 (late), before the sanity checks and study F

**Placebo.** The sign of the target is flipped at random, one draw per date. Everything else is kept. The full
ensemble is refitted on purged blocks, ten times. Expected accuracy: 50%. A mean further than 3 standard errors
from 50% would reveal a leak.

**Reality check.** Bootstrap over dates of the largest t-statistic among all variants tried in studies A to E
against the benchmark, with differences centred (White 2000, studentised as in Hansen 2005). It answers: could
the best of everything we tried be this good by luck? It covers the variants, not the walk-forward period.

**Study F (purged blocks, exploratory).** Suggested by the error analysis: group 3 shows almost no one-day
persistence. One Holm family of two, against the ensemble.
- F1: the logistic member is fitted separately in each group.
- F2: group indicators and their products with the scaled 1-day and 5-day returns, for all members.

## Addition, 2026-12-14 (late), before study G (purged blocks, exploratory)

How small can the model be? The error analysis suggests two ingredients: yesterday's move and the drift of the
allocation. Logistic regressions, standardised inputs, same penalty as before:

- **G1**, two inputs: scaled `RET_1`, allocation drift.
- **G2**, five inputs: G1 plus the scaled means of days 2 to 5 and 6 to 20, and the date mean of scaled `RET_1`.

Compared with the benchmark (is it better?) and with the ensemble (how much is lost?). Holm over these four
comparisons. A small model within 0.15 pt of the ensemble would be the preferred one to explain, not the one to
submit.

## Addition, 2026-12-14 (late), before study H (purged blocks, exploratory)

`run_drift.py` shows that the drift of an allocation is stable across blocks (mean correlation 0.40, against less
than 0.03 by chance) and concentrated in fast allocations. One Holm family of two, against the ensemble:

- **H-1. Empirical Bayes shrinkage.** Replace the arbitrary constant 500 by noise variance / variance of true
  drifts, estimated in the training fold (about 270 on the whole sample).
- **H-2. Neighbours in turnover.** The four groups have similar ranges of turnover, as if comparable rules were run
  on four universes. Add the mean drift of the six allocations with the closest log-turnover, itself excluded.

## Addition, 2026-12-14 (late), before study I and the learning curve (purged blocks, exploratory)

Lead-lag was positive in C3 and D2 (+0.08 to +0.10 pt) without being significant. Study I refines it. Each version is
a fourth equal member of the ensemble. One Holm family of three, against the ensemble:

- **I1.** Ten factors estimated inside each group, predicting the allocations of that group only.
- **I2.** Factors of days 1 and 2 together (ten each).
- **I3.** Ten factors predicting the part of the scaled target left by the allocation's own last return.

**Learning curve (descriptive).** Benchmark and five-input logistic trained on 10, 25, 50 and 100% of the training dates
of each fold, drawn at random in runs of 20 consecutive days. Is the problem short of data or short of signal?

## Addition, 2026-12-15, before the delay test and the leaderboard simulation (descriptive)

**Execution delay.** If one-day momentum comes from stale prices, it cannot be traded. Information of day 1 is hidden
(`RET_1` and its date mean) and the small logistic regression is refitted on days 2 to 20, with and without the drift.
Accuracy and gross return per position, on purged blocks and walk-forward. No threshold is attached: this measures what would remain.

**Leaderboard.** Walk-forward dates are resampled in sets of 60 and 120. Distribution of the score of the ensemble and of
its difference with the benchmark: how often would the better model lose?

## Addition, 2026-12-15, before study J (purged blocks, exploratory)

`run_decay.py` shows that persistence faded, and that it vanished in the oldest allocations only. A model cannot know
the date, but it can see the last 20 days. **Recent persistence** = mean over the window of the 19 products of consecutive
returns, divided by the mean squared return. It uses inputs only. One Holm family of three, against the ensemble:

- **J1.** Recent persistence of the allocation, and its product with the scaled last return.
- **J2.** Recent persistence averaged over the group on that date, and its product with the scaled last return.
- **J3.** J1 and J2 together.

If one is significant, it is scored once in walk-forward, reported as a repeated look.

## Addition, 2026-12-15, before the stability checks (descriptive, walk-forward and purged blocks)

Nothing is selected here. (1) Five seeds for the date parts used in the encoding and for the trees: how far does the gain of the ensemble
move? (2) Member scores are divided by the standard deviation of the previous evaluation fold instead of the current
one, as a live system would do (the first fold is excluded from this comparison). (3) Number of new dates needed to
confirm the walk-forward gain over the benchmark, two-sided 5% test, 80% power.

## Corrections after the second review, 2026-12-15 (written before the reruns)

1. Studies A and B were reported on the first folds, with the in-sample encoding. Both are rerun with the same families
   on the corrected folds and the nested encoding (`--corrected`). The report uses the corrected runs, whatever they show.
2. Delay test: trailing volatility still contained `RET_1`, and the windows were not shifted. Both are fixed. Dates of
   the leaderboard simulation are now drawn with replacement.
3. Reality check: it covered studies A to E and counted 7 dates that are never scored. It now covers A to J, without
   duplicates, on scored dates only.
4. Decay: half-years no longer straddle the gaps between segments, and the last incomplete quarter is dropped from the trend.
5. Calibration: 20 days are purged between the blocks used for scaling and the block scored.
6. I3 kept the prediction from the own last return inside the member. It is a two-stage forecast, not a pure residual factor.
