# Data dictionary

Figures come from `reports/eda_summary.json` (`scripts/run_eda.py`).

| Column | Type | Meaning | Missing (train) |
|---|---|---|---|
| `ROW_ID` | int | Unique row key. Train 0 to 527072, test continues from 527073. | 0 |
| `TS` | str | Anonymised date. The numbering carries no order. | 0 |
| `ALLOCATION` | str | Allocation, stable across dates. | 0 |
| `RET_k`, k = 1..20 | float | Daily return k days ago. `RET_1` is the most recent. | at most 58 rows |
| `SIGNED_VOLUME_k` | float | Weighted traded volume k days ago, rescaled. | `_1`: 73.5%, `_20`: 1.6% |
| `MEDIAN_DAILY_TURNOVER` | float | 20-day median turnover. | 0.7% |
| `GROUP` | int 1..4 | Anonymised family, constant for an allocation. | 0 |
| `target` (y_train) | float | Next-day return. The class is `target > 0`. | 0 |

| | Train | Test |
|---|---|---|
| Rows | 527,073 | 31,870 |
| Dates | 2,522 | 120 |
| Allocations | 278 | 278 (same) |
| Allocations per date | 65 to 276, median 276 | 70 to 278, median 278 |
| Dates in common | 0 | 0 |

## Things to know

- **No duplicate, no infinite value, no zero target.** Files are fingerprinted (SHA-256) in `config.py`.
- **`SIGNED_VOLUME_1` is missing by design.** On 80% of dates it is observed only for a minority of
  allocations (24 of them at most). On the other 20% it is complete, and those dates are 5 trading days
  apart: the pattern behaves like a day of the week. Missingness is therefore information, and filling it
  with 0 silently merges two situations.
- **The universe grows** from 65 to 276 allocations along the inferred order. `ALLOCATION_14` and
  `ALLOCATION_46` appear on 19 training dates only, but on most test dates.
- **Past and present returns differ slightly.** The same day seen from two consecutive windows has a
  correlation of 0.92, not 1. Returns were perturbed, or recomputed with updated weights.
- **Near-duplicate allocations exist** (correlation up to 0.99), so rows overstate the sample size.
