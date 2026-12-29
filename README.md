# QRT asset allocation research

Predicting the sign of the next-day return of systematic asset allocations, from 20 days of anonymised
history. This repository studies the 2026 [Challenge Data](https://challengedata.ens.fr/challenges/167)
problem proposed by Qube Research & Technologies, with an emphasis on **measurement**: what can be
claimed, with what uncertainty, when the signal is worth one or two points of accuracy.

> Status: studies done, full discussion in the [report](reports/REPORT.md). The benchmark and the final ensemble have been submitted once each.

## Findings so far

| Question | Answer |
|---|---|
| Is the official benchmark reproducible? | Yes: 52.22% in cross-validation, fold by fold identical to the published notebook, and 50.79% on the public leaderboard. |
| What does it add to a one-line rule? | "Repeat yesterday's sign" scores 51.89%. LightGBM adds 0.20 pt on purged folds (95% CI 0.01 to 0.39) and 0.05 pt in walk-forward. |
| Do shuffled dates hide overlapping windows? | Yes. 99% of training dates have their next trading day in the sample. At short shifts, test windows overlap the training set no more than chance. |
| Does this overlap inflate the benchmark score? | Barely: +0.08 pt (95% CI −0.05 to 0.21), measured with the first, less strict folds. Splitting rows of one date does: +0.41 pt. |
| Is the signal stationary? | No. The momentum rule scores 53 to 56% in the oldest part of the sample, 50 to 52% afterwards. |
| Why does one group fail? | Momentum died out in the 65 oldest allocations, all in group 3: 53 to 56% in the first six half-years, 49% on average in the last eight. |
| Does any single change help? | None of seven pre-registered changes is significant after Holm correction. An earlier run said one was, because of two flaws found in review. |
| What does our model add? | An equal-weight ensemble with allocation history: +0.41 pt over the benchmark on purged folds (95% CI 0.25 to 0.56), +0.32 pt in walk-forward (0.14 to 0.50). Not a fresh test, see the report. |
| Could this gain be a bug or luck? | A placebo target brings the pipeline back to 50.0%. The gain survives a reality check over 50 scores, and a second implementation written from the specification gives +0.38 pt on purged folds and +0.34 pt in walk-forward. |
| How small can the model be? | Five inputs in a logistic regression: 52.39% on purged folds, better than the 53-feature benchmark (52.09%). In walk-forward, 51.68% against 51.47%. |
| Would it survive a one-day delay? | Mostly not. In walk-forward, momentum falls to 49.8% and the small model loses two thirds of its gross return. |
| Would it pay for its trading? | The forecast does not: one day late and at 2 bp per unit traded, it loses 0.14 bp a day. The slow drift earns 0.20 ± 0.10 bp, but it was picked among ten strategies and vanishes if turnover is understated. |
| How noisy is the leaderboard? | The test set has 120 dates. The standard deviation of a score is about 0.65 pt. Confirming our gain would take about 980 new dates. |

![Accuracy of the momentum rule through time](reports/figures/04_regimes.png)

![Every variant tried](reports/figures/11_all_variants.png)

![Official model under ten validation protocols](reports/figures/07_validation_protocols.png)

## Reproduce

The data are not redistributed. Download the files from the challenge page, put them at the repository
root with their original names, then:

```bash
./scripts/setup_env.sh                                # Python 3.12 virtual environment, macOS arm64 tested
.venv/bin/python -m pytest                            # unit tests, plus checks on the official files
.venv/bin/python scripts/run_eda.py                   # figures and reports/eda_summary.json
.venv/bin/python scripts/run_baselines.py             # 9 models x 3 protocols, about 1 minute
.venv/bin/python scripts/run_validation_study.py      # about 4 minutes
.venv/bin/python scripts/run_study_a.py               # pre-registered studies A to L
.venv/bin/python scripts/run_study_b.py
.venv/bin/python scripts/run_study_a.py --corrected   # A and B again, after the code review
.venv/bin/python scripts/run_study_b.py --corrected
.venv/bin/python scripts/run_walk_forward.py          # first confirmation, before the review
.venv/bin/python scripts/run_study_c.py
.venv/bin/python scripts/run_corrected.py             # finalists, after the code review
.venv/bin/python scripts/run_study_d.py
.venv/bin/python scripts/run_study_e.py
.venv/bin/python scripts/run_study_f.py
.venv/bin/python scripts/run_study_g.py
.venv/bin/python scripts/run_study_h.py
.venv/bin/python scripts/run_study_i.py               # needs the scores of study D
.venv/bin/python scripts/run_study_j.py
.venv/bin/python scripts/run_study_k.py               # trading costs, then its checks
.venv/bin/python scripts/run_study_k_checks.py
.venv/bin/python scripts/run_study_l.py               # last accuracy ideas, about 4 minutes
.venv/bin/python scripts/run_robustness.py            # then diagnostics, which reads its scores
.venv/bin/python scripts/run_diagnostics.py
.venv/bin/python scripts/run_drift.py
.venv/bin/python scripts/run_delay.py
.venv/bin/python scripts/run_decay.py
.venv/bin/python scripts/run_stability.py             # seeds, scaling on the past, dates needed
.venv/bin/python scripts/independent_check.py --help  # second implementation, no shared code
.venv/bin/python scripts/run_sanity.py                # placebo and reality check, about 10 minutes
.venv/bin/python scripts/plot_studies.py
.venv/bin/python scripts/plot_costs.py
.venv/bin/python scripts/make_benchmark_submission.py # validated CSV, never uploaded automatically
.venv/bin/python scripts/make_candidate_submissions.py
.venv/bin/python scripts/check_report.py              # report numbers against results/
```

## Layout

- `src/qrtlab/`: data access, features, validation splitters, models, clustered inference, tracking, submission checks.
- `scripts/`: one entry point per study.
- `notebooks/`: commented walk-through of the results.
- `docs/`: [context](docs/CHALLENGE_CONTEXT.md), [data dictionary](docs/DATA_DICTIONARY.md),
  [benchmark audit](docs/BENCHMARK_AUDIT.md), [validation protocol](docs/VALIDATION_PROTOCOL.md),
  [pre-registration](docs/PREREGISTRATION.md), [specification](docs/SPECIFICATION.md).
- `results/`: append-only [experiment registry](results/EXPERIMENTS.md), negative results included.
  Its commit hashes refer to the development history, which is not published here.

## Licence

Code under the [MIT licence](LICENSE). The challenge data are not included and keep their own terms.
Personal project, not affiliated with Qube Research & Technologies.
