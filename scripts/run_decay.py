"""How did the two ingredients evolve? Descriptive, along the inferred order of training days."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qrtlab import plotting as P
from qrtlab.chronology import infer_segments
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy
from qrtlab.experiment import trailing_vol

P.use_style()
d, rng = load_train(), np.random.default_rng(SEED)
seg = infer_segments(d).set_index("TS")
d = d.join(seg, on="TS")
d = d[d["segment"] <= 2].copy()
start = d.groupby("segment")["position"].max().add(1).cumsum().shift(fill_value=0)
d["t"] = d["position"] + d["segment"].map(start)
d["half"] = d["segment"] * 100 + d["position"] // 126  # never across a gap
d["hit"] = (d["RET_1"] > 0) == (d["target"] > 0)
vol = trailing_vol(d)
d["z1"], d["zy"] = (d["RET_1"] / vol).clip(-5, 5), (d["target"] / vol).clip(-5, 5)
first = d.loc[d["t"] < 126, "ALLOCATION"].unique()  # allocations present from the start
d["old"] = d["ALLOCATION"].isin(first)

labels = {h: i for i, h in enumerate(sorted(h for h, g in d.groupby("half") if g["TS"].nunique() >= 60))}
d = d[d["half"].isin(labels)]
d["half"] = d["half"].map(labels)
bounds = d.groupby("segment")["half"].min()
rows = []
for (h, old), g in d.groupby(["half", "old"]):
    if g["TS"].nunique() >= 60:
        r = cluster_accuracy(g["hit"], g["TS"])
        rows.append({"half": int(h), "old": bool(old), "acc": r["acc"], "se": r["se_cluster"], "corr": float(g["z1"].corr(g["zy"])), "n_alloc": int(g["ALLOCATION"].nunique())})
t = pd.DataFrame(rows)
print(t.pivot(index="half", columns="old", values=["acc", "corr"]).round(4).to_string())

# Trend inside the longest segment only, where the order is certain. Permutation of 63-day runs.
out = {"half_years": rows, "oldest_allocations_by_group": d[d["old"]].groupby("ALLOCATION")["GROUP"].first().value_counts().to_dict()}
for label, g in (("all", d), ("present_from_the_start", d[d["old"]])):
    g = g[g["segment"] == 0]
    day = g.groupby("t")["hit"].mean()
    run = (day.index.to_numpy() // 63)
    m = day.groupby(run).mean()[day.groupby(run).size() >= 50].to_numpy()  # drops the last, shorter quarter
    slope = np.polyfit(np.arange(len(m)), m, 1)[0]
    null = np.array([np.polyfit(np.arange(len(m)), rng.permutation(m), 1)[0] for _ in range(5000)])
    out[f"trend_{label}"] = {"points_per_year": float(slope * 4 * 100), "p": float((1 + (np.abs(null) >= abs(slope)).sum()) / 5001), "n_quarters": len(m)}
print({k: v for k, v in out.items() if k != "half_years"})
(RESULTS / "decay.json").write_text(json.dumps(out, indent=1, default=float))
fig, ax = plt.subplots(figsize=(7.4, 3.8))
for old, c, label in ((True, P.BLUE, f"{len(first)} allocations present from the start"), (False, P.ORANGE, "allocations added later")):
    g = t[t["old"] == old]
    ax.errorbar(g["half"] + (0 if old else .15), 100 * g["acc"], 196 * g["se"], fmt="o-", ms=5, lw=1.4, color=c, label=label)
ax.axhline(50, color=P.MUTED, lw=1, ls="--")
for s in (1, 2):
    ax.axvline(bounds[s] - .5, color=P.GRID, lw=2)
ax.set(xlabel="half-year, inferred order (bars: gaps of unknown length)", ylabel="accuracy, % (95% CI)", title="Repeat yesterday's sign: old and new allocations")
ax.set_xticks(range(0, 20, 2))
ax.legend(fontsize=8)
P.save(fig, "14_decay")
