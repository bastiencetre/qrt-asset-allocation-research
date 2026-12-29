"""Break-even cost of each strategy of study K, read from results/. Nothing is refitted."""

import json

import matplotlib.pyplot as plt

from qrtlab import plotting as P
from qrtlab.config import RESULTS

NAMES = {"reference": "repeat the last sign", "k1_sign": "forecast", "k2_smooth": "smoothed forecast", "k4_smooth_filtered": "smoothed, cost filter",
         "k3_drift": "drift", "k5_drift_filtered": "drift, cost filter"}
r = json.loads((RESULTS / "study_k__walk_forward_v2.json").read_text())
P.use_style()
fig, ax = plt.subplots(figsize=(7, 3.8))
for delay, color, marker, label in ((0, P.MUTED, "o", "traded at once"), (1, P.BLUE, "s", "traded one day later")):
    for i, name in enumerate(NAMES):
        b = r[f"{name}__delay_{delay}"]["2"]["break_even"]
        ax.errorbar(b["bp"], i + .18 * (2 * delay - 1), xerr=[[b["bp"] - b["low"]], [b["high"] - b["bp"]]], fmt=marker, ms=5.5, lw=1.6, color=color, label=label if i == 0 else None)
ax.axvline(0, color=P.INK, lw=.8)
ax.axvline(2, color=P.ORANGE, lw=1.2, ls="--")
ax.text(2.06, -.55, "2 bp, the cost tested", fontsize=8, color=P.INK, va="center")
ax.set(yticks=range(len(NAMES)), yticklabels=NAMES.values(), ylim=(5.5, -.85), xlabel="cost per unit traded that cancels the gross return, bp (95% CI)", title="How much trading cost can each strategy pay?")
ax.grid(axis="y", visible=False)
ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, .86))
P.save(fig, "15_break_even")
