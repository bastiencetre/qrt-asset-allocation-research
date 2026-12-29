# Validation protocol

## Dependence structure

1. **Within a date.** The target shares a common component: the date explains 6.6% of its variance, and the
   share of positive signs ranges from 15% to 90% across dates. The design effect of an accuracy is 5 to 7:
   527,073 rows are worth about 100,000 independent ones.
2. **Within a group.** Mean absolute correlation 0.21 within groups, 0.03 between groups.
3. **Across dates.** The 20-day window of day t+1 contains 19 days of the window of day t. Comparing windows
   shows that 99% of training dates have their successor in the sample. The target of a date then
   reappears, with noise, as `RET_1` of its successor (correlation 0.92).
4. **Between train and test.** No date in common and no visible overlap. Test windows do not overlap each
   other either, at shifts of 1, 2, 5 and 10 days: the test set is made of spaced-out dates. Both directions
   (test before and after train) stay at the level of a reversed-lag control.

## How the order was obtained, and its limits

`chronology.py` links two dates when their one-day-shifted windows are mutual best matches. No assumption is
made on `DATE_xxxx`. Training dates fall into three long segments (1609, 518 and 388 days) and 7 other
dates (one segment of 3 days, four single days), which stay in training only. The gaps between segments and their relative order are unknown.

**Policy.** The order is used to build validation folds, never as a feature. It is never inferred on the test
set, and the code refuses to do so. Copying a future `RET_1` into a past target would be leakage, even in
training. Models able to look up neighbouring dates (nearest neighbours, date-level target encoding) are
excluded unless evaluated with purged folds.

## Protocols compared (official LightGBM)

| Protocol | Accuracy | Clustered SE | Comment |
|---|---|---|---|
| K-fold on rows | 52.62% | 0.16 | Invalid: the same date sits on both sides. |
| K-fold on shuffled dates (official) | 52.22% | 0.16 | Windows overlap. Harmless for this model, unsafe in general. |
| 60-day blocks, 20-day purge | 52.15% | 0.16 | |
| 8 contiguous folds, 20-day purge | 52.14% | 0.16 | Fold standard deviation 1.2 pt: regimes are visible. |
| Expanding walk-forward, 20-day purge | 51.57% | 0.18 | Different dates scored (the last 60%), less training data. |

## Decision (adopted on 2026-12-14)

- **Selection:** 8 contiguous purged folds. All the data, no overlap.
- **Confirmation:** expanding walk-forward, looked at rarely. The test set seems to come after the training
  period (278 allocations, including the two that are rare in training), but this is not proven.
- **Comparison:** paired differences clustered by date, half-year clusters as a robustness check, Holm
  correction across the variants of one study.
- **Acceptance:** a change is kept when its interval excludes 0 on the purged folds and its sign holds in
  walk-forward. Standard error of a paired difference: about 0.1 pt, so gains below 0.2 pt are undetectable.

## What cannot be resolved

Real dates, gaps between segments, position of the test period, public/private split, and the instruments
behind each allocation. The walk-forward period has been used for the baselines, the finalists, and the
finalists again after a code review. It is no longer an independent test.

## Correction of 2026-12-15

Folds of the first studies were purged inside each segment only. The corrected folds (suffix `_v2`) also drop any
training date whose window overlaps a validation date in another segment. The benchmark moves from 52.14% to
52.09% on blocks and from 51.57% to 51.47% in walk-forward.
