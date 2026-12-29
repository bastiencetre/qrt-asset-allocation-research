"""Is the slow drift of study K real? Folds, groups, permutation, long-only book and understated turnover. Descriptive."""

import json

import numpy as np
import pandas as pd

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, SEED, TURNOVER
from qrtlab.data import load_train
from qrtlab.economics import break_even, daily_book, inputs_at, net_summary, units_traded
from qrtlab.validation import walk_forward

COST, N_PERM = 2, 1000
d = load_train()
ts, y = d["TS"].to_numpy(), d["target"].to_numpy()
turn = d[TURNOVER].fillna(d[TURNOVER].median()).to_numpy()
vols = [inputs_at(d, k)[1] for k in (1, 2)]  # one-day delay: today's position, then yesterday's
seg = infer_segments(d)
group, codes = d["GROUP"].to_numpy(), pd.factorize(d["ALLOCATION"])[0]
group_of = pd.Series(group).groupby(codes).first().to_numpy()
splits = list(walk_forward(d["TS"], seg, overlap=overlap_matrix(d)))
ok = np.any([va for _, va in splits], axis=0)
tables = [pd.Series(X.nested_history(d[tr], d[va])["ALLOC_DRIFT"].to_numpy()).groupby(codes[va]).first().reindex(range(codes.max() + 1)).fillna(0).to_numpy() for tr, va in splits]


def position(tables, t, vol):
    p = np.zeros(len(d))
    for table, (_, va) in zip(tables, splits):
        f = table[codes[va]] * vol[va] * 1e4
        p[va] = np.sign(f) * (np.abs(f) > COST * t[va])
    return p


def book(tables, t, m=ok):
    p, q = (position(tables, t, v) for v in vols)
    return daily_book(p[m], q[m], t[m], y[m], ts[m])


p = position(tables, turn, vols[0])
base = book(tables, turn)
out = {"all": net_summary(base, COST), "folds": [net_summary(book(tables, turn, va), COST) for _, va in splits],
       "groups": {str(g): net_summary(book(tables, turn, ok & (group == g)), COST) for g in np.unique(group)},
       "share_long": float((p[ok] > 0).mean()), "share_short": float((p[ok] < 0).mean())}
# Permutation, vectorised over dates: net = p*r - c*|p|*T.
day, dates = pd.factorize(ts[ok])
size, rng, null = np.bincount(day), np.random.default_rng(SEED), []
for _ in range(N_PERM):
    order = np.arange(len(group_of))
    for g in np.unique(group_of):
        i = np.flatnonzero(group_of == g)
        order[i] = rng.permutation(i)
    a, b = (position([table[order] for table in tables], turn, v)[ok] for v in vols)
    null.append((np.bincount(day, weights=1e4 * a * y[ok] - COST * units_traded(a, b, turn[ok])) / size).mean())
out["permutation"] = {"mean": float(np.mean(null)), "q95": float(np.quantile(null, .95)), "p_one_sided": float((1 + np.sum(np.array(null) >= out["all"]["net_bp"])) / (N_PERM + 1))}
one = np.ones(ok.sum())
long = daily_book(one, one, turn[ok], y[ok], ts[ok])
a, b = long["gross"] - COST * long["units"], base["gross"] - COST * base["units"]
beta = np.cov(a, b)[0, 1] / a.var()
alpha = b - beta * a
out["long_only"] = net_summary(long, COST) | {"beta": float(beta), "correlation": float(np.corrcoef(a, b)[0, 1]),
    "alpha_bp": float(alpha.mean()), "alpha_t": float(alpha.mean() / alpha.std() * np.sqrt(len(alpha)))}
out["turnover_floor"] = {}
for floor in (.05, .1, .2):
    t = np.maximum(turn, floor)
    w = book(tables, t)
    out["turnover_floor"][str(floor)] = net_summary(w, COST) | {"held": float(w["held"].mean()), "break_even": break_even(w)}
# Errors grouped by runs of 20 consecutive days, for this strategy.
where = seg.set_index("TS")
run = pd.Series(base.index.map(where["segment"] * 1000 + where["position"] // 20))
net = (base["gross"] - COST * base["units"]).to_numpy()
e = pd.Series(net - net.mean()).groupby(run.to_numpy()).sum()
se = np.sqrt(len(e) / (len(e) - 1) * (e**2).sum()) / len(net)
out["runs_of_20_days"] = {"se": float(se), "t": float(net.mean() / se), "n_runs": len(e)}
# Units with the true position of the day before, on consecutive dates. The order serves this check only.
k = pd.DataFrame({"a": codes, "s": d["TS"].map(where["segment"]), "p": d["TS"].map(where["position"]), "pos": p, "t": turn, "u": units_traded(p, position(tables, turn, vols[1]), turn)})[ok]
m = k.merge(k[["a", "s", "p", "pos"]].assign(p=k["p"] + 1), on=["a", "s", "p"], suffixes=("", "_before"))
out["units_check"] = {"rows": len(m), "from_the_row": float(m["u"].mean()), "from_the_previous_date": float(units_traded(m["pos"], m["pos_before"], m["t"]).mean())}
print(json.dumps(out, indent=1))
(RESULTS / "study_k_checks.json").write_text(json.dumps(out, indent=1))
