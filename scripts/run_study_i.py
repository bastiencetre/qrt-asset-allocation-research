"""Study I: refined lead-lag members, and learning curve. Purged blocks only."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from qrtlab import experiment as X
from qrtlab import plotting as P
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.leadlag import _lookup, _ridge_by_allocation, _wide, factor_leadlag
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold


def by_group(train, rows):
    out = np.zeros(len(rows))
    for g in train["GROUP"].unique():
        j = (rows["GROUP"] == g).to_numpy()
        if j.any():
            out[j] = factor_leadlag(train[train["GROUP"] == g], rows[j])
    return out


def general(train, rows, lags=("RET_1",), residual=False, n_factors=10, alpha=500):
    def z(d, c):
        return (d[c] / X.trailing_vol(d)).clip(-5, 5)

    y = _wide(train, z(train, "target"))
    own, own_new = _wide(train, z(train, "RET_1")).fillna(0), _wide(rows, z(rows, "RET_1")).reindex(columns=y.columns).fillna(0)
    slope = np.zeros(y.shape[1])
    if residual:  # remove one common slope per allocation, shrunk like the rest
        slope = ((own * y).sum() / ((own**2).where(y.notna()).sum() + alpha)).to_numpy()
        y = y - own * slope
    f, f_new = [], []
    for c in lags:
        a = _wide(train, z(train, c)).fillna(0)
        load = np.linalg.svd(a.to_numpy(), full_matrices=False)[2][:n_factors].T
        s = (a.to_numpy() @ load).std(axis=0)
        f.append(a.to_numpy() @ load / s)
        f_new.append(_wide(rows, z(rows, c)).reindex(columns=a.columns).fillna(0).to_numpy() @ load / s)
    beta = _ridge_by_allocation(np.hstack(f), y.to_numpy(), alpha)
    pred = np.hstack(f_new) @ beta + own_new.to_numpy() * slope
    return _lookup(pd.DataFrame(pred, index=own_new.index, columns=y.columns), rows)


d = load_train()
ts, up = d["TS"], (d["target"] > 0).to_numpy()
seg = infer_segments(d)
splits = list(block_kfold(ts, seg, overlap=overlap_matrix(d)))
old = pd.read_parquet(RESULTS / "oof" / "study_d__block_purged_v2.parquet")
makers = {"i1_factors_by_group": by_group, "i2_two_lags": lambda a, b: general(a, b, ("RET_1", "RET_2")),
          "i3_residual_target": lambda a, b: general(a, b, residual=True)}
s = {"ensemble": old["ensemble"].to_numpy()}
alone = {}
for k, f in makers.items():
    alone[k], s[k] = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for tr, va in splits:
        alone[k][va] = f(d[tr], d[va])
        s[k][va] = sum(v / v.std() for v in (*(old[c].to_numpy()[va] for c in ("h7", "h7_log_loss", "logistic")), alone[k][va]))
ok = ~np.isnan(s["ensemble"])
hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
tests = [paired_comparison(hit[k], hit["ensemble"], ts[ok]) for k in makers]
for k, v, p in zip(makers, tests, holm([t["p_value"] for t in tests])):
    out[k] |= {"vs_ensemble": v, "p_holm": p, "alone": float(((alone[k] > 0) == up)[ok].mean())}
    print(f"{k:22s} alone {out[k]['alone']*100:.2f} in ensemble {out[k]['acc']*100:.3f} {v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] p {v['p_value']:.3f} holm {p:.3f}", flush=True)
    log_experiment({"study": "study_i", "hypothesis": k, "features": "ensemble + lead-lag member", "model": k, "protocol": "block_purged_v2",
        "params": {"n_factors": 10, "alpha": 500}, "seed": SEED, "fold_scores": [float((((s[k] > 0) == up)[va]).mean()) for _, va in splits],
        "pooled_accuracy": out[k]["acc"], "se_cluster": out[k]["se_cluster"],
        "conclusion": f"{out[k]['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
        "limitations": "Third look at lead-lag on the same data.",
        "decision": "keep" if v["diff"] > 0 and p < .05 else "reject" if v["diff"] < 0 and p < .05 else "inconclusive"})
pd.DataFrame({"ROW_ID": d["ROW_ID"], **s}).to_parquet(RESULTS / "oof" / "study_i__block_purged_v2.parquet")
(RESULTS / "study_i__block_purged_v2.json").write_text(json.dumps(out, indent=1, default=float))
write_table()

# Learning curve. Whole runs of 20 days are drawn, so that the share of distinct market days is meaningful.
vol = X.trailing_vol(d)
z1 = (d["RET_1"] / vol).clip(-5, 5)
five = pd.DataFrame({"Z_1": z1, "Z_2_5": d[RET[1:5]].mean(axis=1) / vol, "Z_6_20": d[RET[5:]].mean(axis=1) / vol, "DATE_Z_1": z1.groupby(ts).transform("mean")})
bench = X.benchmark_features(d)
run_id = ts.map(seg.set_index("TS").eval("segment * 1000 + position // 20")).to_numpy()
curve = {}
for share in (.1, .25, .5, 1.0):
    for rep in range(1 if share == 1 else 3):
        rng, b, l = np.random.default_rng(100 + rep), np.full(len(d), np.nan), np.full(len(d), np.nan)
        for tr, va in splits:
            runs = np.unique(run_id[tr])
            sub = tr & np.isin(run_id, rng.choice(runs, int(round(share * len(runs))), replace=False))
            b[va] = X.lgbm(bench[sub], d["target"][sub], bench[va])
            h_tr, h_va = X.nested_history.encode_train(d[sub])["ALLOC_DRIFT"], X.nested_history(d[sub], d[va])["ALLOC_DRIFT"]
            a, c = five[sub].assign(D=h_tr), five[va].assign(D=h_va)
            sc = StandardScaler().fit(a)
            l[va] = LogisticRegression(alpha=1000, max_iter=500).fit(sc.transform(a), up[sub]).decision_function(sc.transform(c))
        for name, v in (("benchmark", b), ("five_inputs", l)):
            curve.setdefault(name, {}).setdefault(str(share), []).append(float(((v > 0) == up)[ok].mean()))
    print(share, {k: np.round(np.mean(v[str(share)]) * 100, 2) for k, v in curve.items()}, flush=True)
(RESULTS / "learning_curve.json").write_text(json.dumps(curve, indent=1))
P.use_style()
fig, ax = plt.subplots(figsize=(6, 3.8))
for (name, label), c in zip((("benchmark", "benchmark, 53 features"), ("five_inputs", "logistic, 5 inputs")), (P.MUTED, P.BLUE)):
    x = [100 * float(k) for k in curve[name]]
    ax.plot(x, [100 * np.mean(v) for v in curve[name].values()], marker="o", ms=5, color=c, label=label)
ax.axhline(51.89, color=P.ORANGE, lw=1.2, ls="--", label="repeat yesterday's sign")
ax.set(xlabel="share of the training days used, %", ylabel="accuracy, %", title="Learning curve, purged blocks")
ax.legend(fontsize=8)
P.save(fig, "13_learning_curve")
