# Challenge context

Sources read on 2026-12-14: challenge page 167, FAQ, terms of use and legal notice of Challenge Data.

## Problem

An allocation S holds a weight vector w(S,t) over M instruments during one session, with
`sum_i |w(S,t,i)| = 1`. Its next return is `r(S,t+1) = sum_i w(S,t,i) * r(i,t+1)`. From the last 20 daily
returns, the last 20 signed volumes, the median turnover and a group label, predict whether the next
return is positive: follow the allocation, or bet against it.

- `SIGNED_VOLUME = sum_i w(S,t,i) * V(i,t)`, rescaled on a rolling basis. It is positive when the long
  side trades more than the short side. It is a liquidity tilt, not a signed order flow.
- `MEDIAN_DAILY_TURNOVER` is the median over 20 days of `sum_i |w(S,t,i) - w(S,t-1,i)|`, between 0 (static
  weights) and 2 (full reversal).
- Because allocations can be held long or short, the 50% line is the natural zero of the problem.
- Accuracy weights all rows equally: a 1 bp move counts as much as a 300 bp move. It is neither a P&L nor
  a Sharpe ratio, and ignores costs.

## Rules that matter here

| Topic | What the sources say |
|---|---|
| Submissions | 2 per 24 hours, per person or team. Multiple accounts are forbidden. |
| External data | Allowed when public and freely accessible to every participant (terms, article 2 and 4.6.3). |
| Data licence | Etalab Open Licence by default, unless the challenge states otherwise (article 4.6.1). The page states no other licence. This repository does not redistribute the data anyway. |
| Leaderboards | Public score after each submission. Private ranking updated on 15 June and 15 December. By default the best public submission is the one ranked. |
| Past seasons | Submissions stay open after the season. |
| Reports | Participants are invited to publish a scientific report. |

The terms were read in French on the public site.

## Files

`X_train`, `y_train`, `X_test`, `sample_submission` (CSV) and the official notebook. The submission format
is `ROW_ID,prediction`, with `prediction` in {0, 1}. The target column of `y_train` is named `target`.
