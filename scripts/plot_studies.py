"""Forest plot of every variant tried, read from results/. Nothing is refitted."""

import json

import matplotlib.pyplot as plt

from qrtlab import plotting as P
from qrtlab.config import RESULTS

LABELS = {"h1_vol_scaled_target": "volatility-scaled target", "h2_log_loss": "log-loss on the sign", "h3_scaled_returns": "volatility-scaled inputs",
          "h4_group_context": "group context", "h5_weekday_proxy": "weekday proxy", "h6_no_volumes": "no volumes", "h7_allocation_history": "allocation history",
          "b1_h7_vol_target": "volatility-scaled target", "b2_h7_log_loss": "log-loss on the sign", "b3_h7_group": "group context", "b4a_drift_only": "drift only",
          "b4b_persistence_only": "persistence only", "b5_ridge": "ridge", "b6_logistic": "logistic", "b7_forest": "random forest",
          "c3_ensemble_leadlag": "lead-lag", "c4_ensemble_both": "lead-lag and own memory", "d1_bagged": "bagged trees", "d2_bagged_leadlag": "bagged trees, lead-lag",
          "d3_network": "neural network", "d4_all": "all of the above", "e1_date_weight": "equal weight per date", "e2_move_weight": "weight by move size",
          "e3_turnover_momentum": "turnover x momentum", "e4_market_state": "market state", "e5_hierarchical_drift": "hierarchical drift",
          "f1_logistic_by_group": "logistic per group", "f2_group_momentum": "group x momentum",
          "h1_empirical_bayes": "empirical Bayes shrinkage", "h2_turnover_neighbours": "neighbours in turnover",
          "i1_factors_by_group": "lead-lag by group", "i2_two_lags": "lead-lag, two days", "i3_residual_target": "lead-lag on residual",
          "j1_own": "recent persistence", "j2_group": "recent group persistence", "j3_both": "both persistences",
          "l1_volume": "volume x momentum", "l2_peers": "own and peers' moves", "l3_shallow_trees": "shallow trees member", "l4_all": "all of the above, lead-lag"}


def load(name):
    r = json.loads((RESULTS / name).read_text())
    if isinstance(r, list):
        return [(x["name"], x["diff"], x["ci_low"], x["ci_high"], x["p_holm"]) for x in r if x.get("diff") is not None]
    return [(k, v["vs_ensemble"]["diff"], v["vs_ensemble"]["ci_low"], v["vs_ensemble"]["ci_high"], v["p_holm"])
            for k, v in r.items() if "vs_ensemble" in v and k in LABELS]


blocks = [("A: change to the benchmark", "study_a__block_purged_v2.json"), ("B: change to benchmark + history", "study_b__block_purged_v2.json"),
          ("C: change to the ensemble", "study_c__block_purged.json"), ("D: change to the ensemble", "study_d__block_purged_v2.json"),
          ("E: change to the ensemble", "study_e__block_purged_v2.json"), ("F: change to the ensemble", "study_f__block_purged_v2.json"),
          ("H: change to the ensemble", "study_h__block_purged_v2.json"),
          ("I: change to the ensemble", "study_i__block_purged_v2.json"),
          ("J: change to the ensemble", "study_j__block_purged_v2.json"),
          ("L: change to the ensemble", "study_l__block_purged_v2.json")]
P.use_style()
fig, ax = plt.subplots(figsize=(7.4, 12))
y, ticks, names = 0, [], []
for title, file in blocks:
    ax.text(-0.5, y, title, fontsize=9, fontweight="bold", va="center")
    y += 1
    for name, d, lo, hi, p in load(file):
        color = P.MUTED if p >= .05 else P.BLUE if d > 0 else P.ORANGE
        ax.errorbar(100 * d, y, xerr=[[100 * (d - lo)], [100 * (hi - d)]], fmt="o", ms=5, lw=1.5, color=color)
        ticks.append(y)
        names.append(LABELS[name])
        y += 1
    y += .4
ax.axvline(0, color=P.INK, lw=.8)
ax.set(yticks=ticks, yticklabels=names, xlim=(-.52, .5), xlabel="difference in accuracy, points (95% CI)", title="Every variant tried, purged blocks")
ax.grid(axis="y", visible=False)
ax.invert_yaxis()
fig.text(.01, .03, "After Holm correction within each study. Orange: worse. Grey: inconclusive. Blue would mean better: no variant qualifies.", fontsize=8, color=P.MUTED)
P.save(fig, "11_all_variants")
