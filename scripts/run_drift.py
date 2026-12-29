"""Is the drift of an allocation a stable property? Descriptive, training data only."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qrtlab import plotting as P
from qrtlab.chronology import infer_segments
from qrtlab.config import RESULTS, SEED, TURNOVER
from qrtlab.data import load_train
from qrtlab.experiment import trailing_vol
from qrtlab.validation import block_kfold

P.use_style()
d = load_train()
d["z"] = (d["target"] / trailing_vol(d)).clip(-5, 5)
d["zr"] = d["z"] - d.groupby("TS")["z"].transform("mean")  # relative to the other allocations of the date
d["block"] = -1
for k, (_, va) in enumerate(block_kfold(d["TS"], infer_segments(d))):
    d.loc[va, "block"] = k
d = d[d["block"] >= 0]
out: dict = {}

# 1. Agreement between blocks. Null: allocation labels permuted inside each block and group.
rng = np.random.default_rng(SEED)
group = d.groupby("ALLOCATION")["GROUP"].first()


def agreement(table):
    c = table.corr(min_periods=50).to_numpy()
    return float(np.nanmean(c[np.triu_indices(len(c), 1)]))


for col in ("z", "zr"):
    t = d.pivot_table(index="ALLOCATION", columns="block", values=col, aggfunc="mean")
    size = d.pivot_table(index="ALLOCATION", columns="block", values=col, aggfunc="size")
    t = t.where(size >= 100)
    null = []
    for _ in range(500):
        s = t.copy()
        for g in group.unique():
            i = np.flatnonzero(group.loc[t.index] == g)
            for b in range(t.shape[1]):
                s.iloc[i, b] = t.iloc[rng.permutation(i), b].to_numpy()
        null.append(agreement(s))
    obs = agreement(t)
    out[f"block_agreement_{col}"] = {"mean_correlation": obs, "null_mean": float(np.mean(null)), "null_95": float(np.quantile(null, .95)),
                                     "p": float((1 + sum(v >= obs for v in null)) / 501)}

# 2. Empirical Bayes: the shrinkage constant is noise variance / variance of true drifts.
for col in ("z", "zr"):
    g = d.groupby("ALLOCATION")[col].agg(["mean", "var", "size"])
    g = g[g["size"] >= 100]
    noise = (g["var"] / g["size"]).mean()
    tau2 = g["mean"].var() - noise
    out[f"empirical_bayes_{col}"] = {"sd_observed": float(g["mean"].std()), "sd_noise": float(noise**.5), "sd_true": float(max(tau2, 0) ** .5),
                                     "constant": float(g["var"].mean() / tau2) if tau2 > 0 else None, "n_allocations": len(g)}

# 3. Who drifts?
a = d.groupby("ALLOCATION").agg(drift=("z", "mean"), up=("target", lambda x: (x > 0).mean()), turnover=(TURNOVER, "median"), group=("GROUP", "first"), n=("z", "size"))
a = a[a["n"] >= 100]
out["turnover_vs_drift_spearman"] = float(a["turnover"].corr(a["drift"], method="spearman"))
fast = a.loc[a["turnover"] > 1, "up"]
out["share_of_up_days_turnover_above_1"] = {"n": len(fast), "min": float(fast.min()), "max": float(fast.max())}
a["tq"] = pd.qcut(a["turnover"], 5, labels=False)
out["drift_by_turnover_quintile"] = a.groupby("tq")[["drift", "up", "turnover"]].mean().round(4).to_dict("index")
out["annualised_sharpe_of_median_allocation_by_quintile"] = (a.groupby("tq")["drift"].median() * 252**.5).round(2).to_dict()
(RESULTS / "drift.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
fig, ax = plt.subplots(figsize=(6.4, 4))
for g, c in zip((1, 2, 3, 4), (P.BLUE, P.ORANGE, P.AQUA, P.VIOLET)):
    s = a[a["group"] == g]
    ax.scatter(s["turnover"].clip(lower=1e-4), 100 * s["up"], s=18, color=c, label=f"group {g}", alpha=.8, lw=0)
ax.axhline(50, color=P.MUTED, lw=1, ls="--")
ax.set(xscale="log", xlabel="median daily turnover (log scale)", ylabel="share of positive days, %", title="Fast allocations drift more, in both directions")
ax.legend(ncols=4, fontsize=8, loc="upper left")
P.save(fig, "12_drift_turnover")
