"""What remains with a one-day delay, and what a 120-date leaderboard can show. Descriptive."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy
from qrtlab.validation import block_kfold, walk_forward

d = load_train()
ts, y = d["TS"], d["target"].to_numpy()
up, vol = y > 0, X.trailing_vol(d)
vol_late = d[RET[1:]].std(axis=1).clip(lower=1e-6)  # day 1 is hidden from the delayed models
seg, over = infer_segments(d), overlap_matrix(d)
z1 = (d["RET_1"] / vol).clip(-5, 5)
z2 = (d["RET_2"] / vol_late).clip(-5, 5)
now = pd.DataFrame({"Z_1": z1, "Z_2_5": d[RET[1:5]].mean(axis=1) / vol, "Z_6_20": d[RET[5:]].mean(axis=1) / vol, "DATE": z1.groupby(ts).transform("mean")})
late = pd.DataFrame({"Z_2": z2, "Z_3_6": d[RET[2:6]].mean(axis=1) / vol_late, "Z_7_20": d[RET[6:]].mean(axis=1) / vol_late, "DATE": z2.groupby(ts).transform("mean")})
models = {"five_inputs": (now, True), "delayed_with_drift": (late, True), "delayed_without_drift": (late, False)}
out = {}
protocols = {"block_purged_v2": list(block_kfold(ts, seg, overlap=over)), "walk_forward_v2": list(walk_forward(ts, seg, overlap=over))}


def economics(s, ok, vol):
    """Gross return per position in bp with its date-clustered error, and Sharpe of the scaled book."""
    g = pd.DataFrame({"ts": ts[ok], "bp": 1e4 * np.sign(s[ok]) * y[ok], "z": np.sign(s[ok]) * (y / vol.to_numpy())[ok]})
    m, by = g["bp"].mean(), g.groupby("ts")["bp"].agg(["sum", "size"])
    g_n = len(by)
    se = np.sqrt(g_n / (g_n - 1) * ((by["sum"] - by["size"] * m) ** 2).sum()) / len(g)
    day = g.groupby("ts")["z"].mean()
    return {"gross_bp": float(m), "gross_bp_se": float(se), "gross_sharpe": float(day.mean() / day.std() * 252**.5)}


for p, splits in protocols.items():
    s = {"momentum_1d": z1.to_numpy(), "momentum_delayed": z2.to_numpy()}
    s |= {k: np.full(len(d), np.nan) for k in (*models, "drift_only")}
    for tr, va in splits:
        h_tr, h_va = X.nested_history.encode_train(d[tr])["ALLOC_DRIFT"], X.nested_history(d[tr], d[va])["ALLOC_DRIFT"]
        s["drift_only"][va] = h_va
        for k, (x, drift) in models.items():
            a, b = (x[tr].assign(D=h_tr), x[va].assign(D=h_va)) if drift else (x[tr], x[va])
            sc = StandardScaler().fit(a)
            s[k][va] = LogisticRegression(alpha=1000, max_iter=500).fit(sc.transform(a), up[tr]).decision_function(sc.transform(b))
    if p == "walk_forward_v2":
        s["ensemble"] = pd.read_parquet(RESULTS / "oof" / "ensemble_wf.parquet")["score"].to_numpy()
    ok = ~np.isnan(s["five_inputs"])
    out[p] = {k: {**cluster_accuracy(((v > 0) == up)[ok], ts[ok]), **economics(v, ok, vol_late if "delayed" in k else vol)} for k, v in s.items()}
    print(p)
    print(pd.DataFrame(out[p]).T[["acc", "se_cluster", "gross_bp", "gross_bp_se", "gross_sharpe"]].round(4).to_string())

# Leaderboard simulation on walk-forward dates.
splits = protocols["walk_forward_v2"]
bench = X.out_of_fold(X.Variant("", ""), d, splits)
ens = s["ensemble"]
ok = ~np.isnan(bench)
codes, dates = pd.factorize(ts[ok])
n = np.bincount(codes)
a = np.bincount(codes, weights=((ens > 0) == up)[ok])
b = np.bincount(codes, weights=((bench > 0) == up)[ok])
rng = np.random.default_rng(SEED)
out["leaderboard"] = {}
for size in (60, 120):
    i = np.array([rng.choice(len(dates), size) for _ in range(20000)])
    sa, sb = a[i].sum(1) / n[i].sum(1), b[i].sum(1) / n[i].sum(1)
    out["leaderboard"][str(size)] = {"ensemble_mean": float(sa.mean()), "ensemble_sd": float(sa.std()), "q05": float(np.quantile(sa, .05)), "q95": float(np.quantile(sa, .95)),
        "share_below_observed_0.50926": float((sa <= .5092563539378726).mean()), "difference_mean": float((sa - sb).mean()), "difference_sd": float((sa - sb).std()),
        "better_model_loses": float((sa < sb).mean())}
print(json.dumps(out["leaderboard"], indent=1))
(RESULTS / "delay.json").write_text(json.dumps(out, indent=1, default=float))
