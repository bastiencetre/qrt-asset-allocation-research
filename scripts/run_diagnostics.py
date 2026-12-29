"""Calibration and error analysis of the walk-forward ensemble. Descriptive: selects no model."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from qrtlab import experiment as X
from qrtlab import plotting as P
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, TURNOVER
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, paired_comparison
from qrtlab.validation import walk_forward

P.use_style()
d = load_train()
d["s"] = pd.read_parquet(RESULTS / "oof" / "ensemble_wf.parquet")["score"].to_numpy()
seg = infer_segments(d)
folds = list(walk_forward(d["TS"], seg, overlap=overlap_matrix(d)))
d["fold"] = -1
for k, (_, va) in enumerate(folds):
    d.loc[va, "fold"] = k
vol = X.trailing_vol(d)
d["up"], d["z"] = d["target"] > 0, d["RET_1"] / vol
d["hit"], d["mom"] = (d["s"] > 0) == d["up"], (d["RET_1"] > 0) == d["up"]
d["tq"] = pd.qcut(d[TURNOVER], 5, labels=False)
w = d[d["fold"] >= 0].join(seg.set_index("TS")[["segment", "position"]], on="TS")
out: dict = {}

# 1. Calibration. Platt scaling is fitted on earlier validation blocks only, so block 0 is not scored.
w["p"] = np.nan
for k in range(1, len(folds)):
    b = seg.set_index("TS").loc[w.loc[w["fold"] == k, "TS"].unique()].groupby("segment")["position"].min()
    near = w["segment"].map(b).sub(w["position"]).between(1, 20)  # 20-day purge before the scored block
    past = w[(w["fold"] < k) & ~near]
    m = LogisticRegression(alpha=1e-6).fit(past[["s"]], past["up"])
    w.loc[w["fold"] == k, "p"] = m.predict_proba(w.loc[w["fold"] == k, ["s"]])[:, 1]
c = w.dropna(subset=["p"]).copy()
base = np.concatenate([np.full((c["fold"] == k).sum(), w.loc[w["fold"] < k, "up"].mean()) for k in range(1, len(folds))])
c = c.sort_values("fold", kind="stable")


def losses(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": float(-np.mean(np.where(y, np.log(p), np.log(1 - p)))), "brier": float(np.mean((p - y) ** 2))}


y = c["up"].to_numpy()
c["bin"] = pd.qcut(c["p"], 10, labels=False)
rel = [{"predicted": float(g["p"].mean()), **cluster_accuracy(g["up"], g["TS"])} for _, g in c.groupby("bin")]
slope = LogisticRegression(alpha=1e-6).fit(np.log(c[["p"]] / (1 - c[["p"]])), y)
out["calibration"] = {"model": losses(c["p"].to_numpy(), y), "base_rate": losses(base, y), "reliability": rel,
                      "ece": float(sum(r["n"] * abs(r["predicted"] - r["acc"]) for r in rel) / len(c)),
                      "recalibration_slope": float(slope.coef_[0, 0]), "recalibration_intercept": float(slope.intercept_[0])}


# 2. Where does it work? Accuracy, momentum, and lag-1 rank correlation in each slice.
def describe(g):
    return {**{k: v for k, v in cluster_accuracy(g["hit"], g["TS"]).items() if k in ("acc", "se_cluster", "n")},
            "momentum": float(g["mom"].mean()), "vs_momentum": paired_comparison(g["hit"], g["mom"], g["TS"])["diff"],
            "lag1_rank_corr": float(g["z"].corr(g["target"] / vol[g.index], method="spearman")),
            "share_long": float((g["s"] > 0).mean()), "up": float(g["up"].mean()),
            "median_turnover": float(g[TURNOVER].median()), "median_vol_bp": float(vol[g.index].median() * 1e4),
            "n_allocations": int(g["ALLOCATION"].nunique())}


out["group"] = {str(k): describe(g) for k, g in w.groupby("GROUP")}
out["turnover"] = {str(int(k)): describe(g) for k, g in w.groupby("tq")}
out["fold"] = {str(k): describe(g) for k, g in w.groupby("fold")}
out["group_by_fold"] = {f"{a}|{b}": round(float(g["hit"].mean()), 4) for (a, b), g in w.groupby(["GROUP", "fold"])}
out["group_by_turnover"] = {f"{a}|{int(b)}": {"acc": round(float(g["hit"].mean()), 4), "n": len(g)} for (a, b), g in w.groupby(["GROUP", "tq"])}

# 3. Group 3 against the rest inside the same dates: is the gap larger than noise?
g3 = w.assign(g=w["GROUP"] == 3).groupby(["TS", "g"])["hit"].mean().unstack().dropna()
gap = g3[True] - g3[False]
out["group3_gap"] = {"mean": float(gap.mean()), "se": float(gap.std() / np.sqrt(len(gap))), "n_dates": len(gap)}

# 4. Does lag-1 persistence survive when yesterday's move is small, or after removing the date mean?
w["absz"] = pd.qcut(w["z"].abs(), 5, labels=False)
out["previous_move_size"] = {str(int(k)): describe(g) for k, g in w.groupby("absz")}
zt = w["target"] / vol[w.index]
rz, rt = w["z"] - w.groupby("TS")["z"].transform("mean"), zt - zt.groupby(w["TS"]).transform("mean")
mz, mt = w.groupby("TS")["z"].mean(), zt.groupby(w["TS"]).mean()
out["persistence"] = {"total": float(w["z"].corr(zt)), "within_date": float(rz.corr(rt)), "date_mean": float(mz.corr(mt)), "n_dates": len(mz)}
market = np.sign(w.groupby("TS")["s"].transform("mean")) > 0
out["market_call"] = {"date_direction_only": cluster_accuracy(market == w["up"], w["TS"]),
                      "ensemble_minus_direction": paired_comparison(w["hit"], market == w["up"], w["TS"])}

# 5. Autocorrelation by lag, over all training dates.
zt_all = d["target"] / vol
out["lag_rank_corr"] = {r: float((d[r] / vol).corr(zt_all, method="spearman")) for r in RET}

(RESULTS / "diagnostics.json").write_text(json.dumps(out, indent=1, default=float))
cal = out["calibration"]
print("calibration", {k: v for k, v in cal.items() if k != "reliability"})
for r in rel:
    print(f"  p {r['predicted']*100:.2f} observed {r['acc']*100:.2f} ± {r['se_cluster']*100:.2f}")
for name in ("group", "turnover", "fold", "previous_move_size"):
    print(name)
    print(pd.DataFrame(out[name]).T.round(4).to_string())
for name in ("group_by_fold", "group_by_turnover", "group3_gap", "persistence", "market_call", "lag_rank_corr"):
    print(name, out[name])

fig, ax = plt.subplots(figsize=(5, 4.4))
lim = [100 * min(r["predicted"] for r in rel) - 1, 100 * max(r["predicted"] for r in rel) + 1]
ax.plot(lim, lim, color=P.MUTED, lw=1, ls="--")
ax.errorbar([100 * r["predicted"] for r in rel], [100 * r["acc"] for r in rel], [196 * r["se_cluster"] for r in rel], fmt="o", ms=6, color=P.BLUE, lw=1.6)
ax.set(xlabel="predicted probability of a rise, %", ylabel="observed frequency, % (95% CI)", title="Reliability, walk-forward")
P.save(fig, "10_calibration")
