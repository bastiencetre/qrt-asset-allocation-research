"""Robustness of the ensemble finalist: seeds, slices, calibration, economic reading."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_study_b import logistic

from qrtlab import experiment as X
from qrtlab import plotting as P
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, TURNOVER
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy
from qrtlab.validation import walk_forward

P.use_style()
d = load_train()
seg = infer_segments(d)
y, ts = d["target"].to_numpy(), d["TS"].to_numpy()
up, out = y > 0, {}
H, V = X.nested_history, X.Variant
wf = list(walk_forward(d["TS"], seg, overlap=overlap_matrix(d)))


def ensemble(splits, seed=42, **params):
    """Equal-weight mean of three scores, standardised inside each validation block."""
    extra = {"seed": seed, **params}
    members = [V("a", "", fold_features=H, params=extra),
               V("b", "", target=X.sign_target, params={"objective": "binary", **extra}, fold_features=H),
               V("c", "", features=X.scaled_returns, target=X.sign_target, fit_predict=logistic, fold_features=H)]
    total = np.zeros(len(d))
    for m in members:
        s = X.out_of_fold(m, d, splits)
        for _, va in splits:
            total[va] += s[va] / s[va].std()
    total[~np.any([va for _, va in splits], axis=0)] = np.nan
    return total


def acc(score, mask=None):
    m = ~np.isnan(score) if mask is None else ~np.isnan(score) & mask
    return cluster_accuracy(((score > 0) == up)[m], ts[m])


base = ensemble(wf)
out["walk_forward"] = acc(base)
# Seeds only act when rows and columns are subsampled.
sub = {"bagging_fraction": .5, "bagging_freq": 1, "feature_fraction": .5}
out["seeds_walk_forward"] = [acc(ensemble(wf, s, **sub))["acc"] for s in range(5)]
print("seeds", np.round(out["seeds_walk_forward"], 5), flush=True)
vol = X.trailing_vol(d)
slices = {"group": d["GROUP"], "turnover_quintile": pd.qcut(d[TURNOVER], 5, labels=False),
          "volatility_quintile": pd.qcut(vol, 5, labels=False)}
out["slices"] = {n: {str(k): acc(base, (s == k).to_numpy()) for k in sorted(s.dropna().unique())} for n, s in slices.items()}
ok = ~np.isnan(base)
conf = pd.qcut(np.abs(base[ok]), 10, labels=False)
hit = ((base > 0) == up)[ok]
out["confidence_deciles"] = [cluster_accuracy(hit[conf == k], ts[ok][conf == k]) for k in range(10)]
# Economic reading: equal-weighted long/short by sign, gross of costs, volatility-scaled positions.
pnl = pd.DataFrame({"ts": ts[ok]})
for name, sc in (("ensemble", base[ok]), ("momentum_1d", d["RET_1"].to_numpy()[ok]), ("always_long", np.ones(ok.sum()))):
    pnl[name] = np.sign(sc) * (y / vol.to_numpy())[ok]
daily = pnl.groupby("ts").mean()
out["gross_sharpe_annualised"] = (daily.mean() / daily.std() * np.sqrt(252)).to_dict()
out["trim_top1pct_moves"] = acc(base, np.abs(y / vol.to_numpy()) < np.nanquantile(np.abs(y / vol), .99))
(RESULTS / "robustness.json").write_text(json.dumps(out, indent=1, default=float))
pd.DataFrame({"ROW_ID": d["ROW_ID"], "score": base}).to_parquet(RESULTS / "oof" / "ensemble_wf.parquet")
print({k: {j: (round(r["acc"] * 100, 2), round(r["se_cluster"] * 100, 2)) for j, r in v.items()} for k, v in out["slices"].items()})
print([round(r["acc"] * 100, 2) for r in out["confidence_deciles"]], out["gross_sharpe_annualised"], out["trim_top1pct_moves"]["acc"])
fig, ax = plt.subplots(figsize=(7, 3.6))
r = out["confidence_deciles"]
ax.axhline(50, color=P.MUTED, lw=1, ls="--")
ax.errorbar(range(1, 11), [100 * k["acc"] for k in r], [196 * k["se_cluster"] for k in r], fmt="o", ms=6, color=P.BLUE, lw=1.6)
ax.set(xlabel="decile of |score|", ylabel="accuracy, % (95% CI)", xticks=range(1, 11), title="Ensemble, walk-forward: accuracy by confidence")
P.save(fig, "09_confidence")
