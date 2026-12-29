"""Study K: can the signal pay for its trading? Walk-forward, costs charged on the units implied by the median turnover."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, SEED, TURNOVER
from qrtlab.data import load_train
from qrtlab.economics import break_even, daily_book, inputs_at, net_summary
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import walk_forward

COSTS, SMOOTH = (.5, 1, 2, 5), 4  # four offsets: the smoothed forecast of the day before must fit in the window
d = load_train()
ts, y = d["TS"], d["target"].to_numpy()
turn = d[TURNOVER].fillna(d[TURNOVER].median()).to_numpy()
at = {k: inputs_at(d, k) for k in range(6)}
splits = list(walk_forward(ts, infer_segments(d), overlap=overlap_matrix(d)))
ok = np.any([va for _, va in splits], axis=0)
drift = np.zeros(len(d))
fc = {}  # (delay, offset) -> forecast in bp made with the information available `offset` days ago
for delay in (0, 1):
    for k in range(delay, 6):
        fc[delay, k] = np.zeros(len(d))
for tr, va in splits:
    h_tr, h_va = X.nested_history.encode_train(d[tr])["ALLOC_DRIFT"].to_numpy(), X.nested_history(d[tr], d[va])["ALLOC_DRIFT"].to_numpy()
    drift[va] = h_va * 1e4  # in units of volatility
    for delay in (0, 1):
        x, v = at[delay]
        m = LinearRegression().fit(np.column_stack([x[tr], h_tr]), np.clip(y[tr] / v[tr], -5, 5))
        for k in range(delay, 6):
            x, v = at[k]
            fc[delay, k][va] = m.predict(np.column_stack([x[va], h_va])) * v[va] * 1e4


def smooth(delay, start):
    return np.mean([fc[delay, k] for k in range(start, start + SMOOTH)], axis=0)


def positions(name, delay, cost):
    """Position held today and the one held yesterday, both from this row."""
    if name == "reference":
        return tuple(np.sign(at[k][0]["Z_1"].to_numpy()) for k in (delay, delay + 1))
    if name == "k1_sign":
        return np.sign(fc[delay, delay]), np.sign(fc[delay, delay + 1])
    if name in ("k3_drift", "k5_drift_filtered"):
        now, before = drift * at[delay][1], drift * at[delay + 1][1]
    else:
        now, before = smooth(delay, delay), smooth(delay, delay + 1)
    if name in ("k4_smooth_filtered", "k5_drift_filtered"):
        return np.sign(now) * (np.abs(now) > cost * turn), np.sign(before) * (np.abs(before) > cost * turn)
    return np.sign(now), np.sign(before)


names = {"reference": "repeat yesterday's sign", "k1_sign": "forecast, sign", "k2_smooth": "smoothed forecast", "k3_drift": "drift only",
         "k4_smooth_filtered": "smoothed, cost filter", "k5_drift_filtered": "drift, cost filter"}
out = {}
for delay in (0, 1):
    for name in names:
        res = {}
        for c in COSTS:
            now, before = positions(name, delay, c)
            book = daily_book(now[ok], before[ok], turn[ok], y[ok], ts[ok])
            res[str(c)] = net_summary(book, c) | {"gross_bp": float(book["gross"].mean()), "units": float(book["units"].mean()),
                                                  "held": float(book["held"].mean()), "break_even": break_even(book)}
        out[f"{name}__delay_{delay}"] = res
        r = res["2"]
        print(f"delay {delay} {name:20s} gross {r['gross_bp']:.2f} units {r['units']:.2f} held {r['held']:.2f} break-even {r['break_even']['bp']:.2f}"
              f" [{r['break_even']['low']:.2f},{r['break_even']['high']:.2f}] net " + " ".join(f"{c}:{res[str(c)]['net_bp']:+.2f}±{res[str(c)]['se']:.2f}" for c in COSTS), flush=True)
main = out["k4_smooth_filtered__delay_1"]["2"]
now, before = positions("k4_smooth_filtered", 1, 2)
folds = [net_summary(daily_book(now[va], before[va], turn[va], y[va], ts[va]), 2)["net_bp"] for _, va in splits]
print("PRIMARY folds", np.round(folds, 2), "net", main["net_bp"], "p", main["p_positive"])
log_experiment({"study": "study_k", "hypothesis": "The smoothed, cost-filtered forecast with a one-day delay earns a positive net return at 2 bp per unit.",
    "features": "five inputs", "model": "k4_smooth_filtered__delay_1", "protocol": "walk_forward_v2", "params": {"cost_bp": 2, "smoothing": SMOOTH}, "seed": SEED,
    "fold_scores": folds,
    "conclusion": f"Net {main['net_bp']:+.3f} bp a day (SE {main['se']:.3f}, one-sided p={main['p_positive']:.3f}).",
    "limitations": "Scores are net bp a day, not accuracies. Units implied by the median turnover, no netting between allocations, period already seen.", "decision": "keep" if main["p_positive"] < .05 else "reject"})
(RESULTS / "study_k__walk_forward_v2.json").write_text(json.dumps(out, indent=1))
write_table()
