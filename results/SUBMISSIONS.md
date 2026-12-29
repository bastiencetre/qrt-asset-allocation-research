# Submissions

Public scores are recorded for traceability. They are not used to select models.

| Date | File | Model | Purged CV | Walk-forward | Public score | Purpose | SHA-256 |
|---|---|---|---|---|---|---|---|
| 2026-12-14 | benchmark_lgbm.csv | Official LightGBM, refit on all rows | 52.09% (v2 folds) | 51.47% (v2 folds) | 0.5079385001568874 | End-to-end check of the pipeline. Matches the published 0.5079. | `9cec70321411deab` |
| 2026-12-14 | ensemble_v1.csv | Equal-weight ensemble with allocation history | 52.50% (v2 folds) | 51.79% (v2 folds) | 0.5092563539378726 | Score the final model once. +0.13 pt over the benchmark, well within noise. | `6ed1dc9d39615d59` |
