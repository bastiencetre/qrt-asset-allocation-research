"""Single walk-forward confirmation of the three pre-registered finalists."""

import json

import numpy as np
import pandas as pd
from run_study_b import logistic

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments
from qrtlab.config import RESULTS
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, paired_comparison
from qrtlab.tracking import write_table
from qrtlab.validation import walk_forward

d = load_train()
splits = list(walk_forward(d["TS"], infer_segments(d)))
H, V = X.allocation_history, X.Variant
_, oof = X.run_study("finalists", V("benchmark", "Reference."), [
    V("h7", "H7 persists out of time.", fold_features=H),
    V("logistic", "The linear classifier persists out of time.", features=X.scaled_returns,
      target=X.sign_target, fit_predict=logistic, fold_features=H),
    V("h7_log_loss", "Ensemble member, not a finalist.", target=X.sign_target,
      params={"objective": "binary"}, fold_features=H),
], d, splits, "walk_forward")
up, ts = (d["target"] > 0).to_numpy(), d["TS"].to_numpy()
# Each fold is standardised alone: no information from later folds.
mix = np.full(len(d), np.nan)
for _, va in splits:
    mix[va] = sum(oof[k][va] / oof[k][va].std() for k in ("h7", "h7_log_loss", "logistic"))
ok = ~np.isnan(mix)
hits = {k: ((v > 0) == up)[ok] for k, v in {**oof, "ensemble": mix}.items()}
hits["momentum_1d"] = ((d["RET_1"] > 0).to_numpy() == up)[ok]
out = {k: {**cluster_accuracy(h, ts[ok]), "vs_benchmark": paired_comparison(h, hits["benchmark"], ts[ok]),
           "folds": [float(((h == 1)[va[ok]]).mean()) for _, va in splits]} for k, h in hits.items()}
(RESULTS / "finalists.json").write_text(json.dumps(out, indent=1, default=float))
pd.DataFrame({"ROW_ID": d["ROW_ID"], "ensemble": mix}).to_parquet(RESULTS / "oof" / "finalists_ensemble.parquet")
for k, r in out.items():
    v = r["vs_benchmark"]
    print(f"{k:12s} {r['acc']*100:.2f} diff {v['diff']*100:+.2f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}]", np.round(r["folds"], 4))
write_table()
