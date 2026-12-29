"""Study B: combinations, ablation of H7 and model families, all compared with H7.

`--corrected` uses the folds and the encoding fixed after review.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS
from qrtlab.data import load_train
from qrtlab.evaluation import paired_comparison
from qrtlab.tracking import write_table
from qrtlab.validation import block_kfold


def ridge(a, y, b):
    return make_pipeline(StandardScaler(), Ridge(1000)).fit(a.fillna(0), y).predict(b.fillna(0))


def logistic(a, y, b):
    m = make_pipeline(StandardScaler(), LogisticRegression(alpha=1000, max_iter=500))
    return m.fit(a.fillna(0), y > 0.5).decision_function(b.fillna(0))


def forest(a, y, b):
    m = RandomForestRegressor(200, max_depth=6, min_samples_leaf=500, max_features=0.33, max_samples=0.3,
                              n_jobs=10, random_state=42)
    return m.fit(a.fillna(0), y).predict(b.fillna(0))


def only(col, history):
    def f(tr, rows):
        return history(tr, rows)[[col]]

    if hasattr(history, "encode_train"):
        f.encode_train = lambda tr: history.encode_train(tr)[[col]]
    return f


if __name__ == "__main__":
    d = load_train()
    fixed = "--corrected" in sys.argv
    splits = list(block_kfold(d["TS"], infer_segments(d), overlap=overlap_matrix(d) if fixed else None))
    H, V = X.nested_history if fixed else X.allocation_history, X.Variant
    binary = {"objective": "binary"}
    _, oof = X.run_study("study_b", V("h7", "Parent: benchmark plus allocation history.", fold_features=H), [
        V("b1_h7_vol_target", "B1: H1 adds to H7.", target=X.vol_scaled_target, fold_features=H),
        V("b2_h7_log_loss", "B2: H2 adds to H7.", target=X.sign_target, params=binary, fold_features=H),
        V("b3_h7_group", "B3: H4 adds to H7.", features=X.group_context, fold_features=H),
        V("b4a_drift_only", "B4: drift carries H7.", fold_features=only("ALLOC_DRIFT", H)),
        V("b4b_persistence_only", "B4: persistence carries H7.", fold_features=only("ALLOC_PERSISTENCE", H)),
        V("b5_ridge", "B5: a linear model is enough.", features=X.scaled_returns, target=X.vol_scaled_target, fit_predict=ridge, fold_features=H),
        V("b6_logistic", "B6: a linear classifier is enough.", features=X.scaled_returns, target=X.sign_target, fit_predict=logistic, fold_features=H),
        V("b7_forest", "B7: bagging beats boosting on noise.", target=X.vol_scaled_target, fit_predict=forest, fold_features=H),
    ], d, splits, "block_purged_v2" if fixed else "block_purged")
    if not fixed:  # the corrected ensemble is scored in run_corrected.py
        up, ts = (d["target"] > 0).to_numpy(), d["TS"].to_numpy()
        ok = ~np.isnan(oof["h7"])
        mix = sum(oof[k] / np.nanstd(oof[k]) for k in ("h7", "b2_h7_log_loss", "b6_logistic"))
        hit, ref = (mix > 0) == up, (oof["h7"] > 0) == up
        res = {"acc": hit[ok].mean(), **paired_comparison(hit[ok], ref[ok], ts[ok])}
        pd.Series(res).to_json(RESULTS / "study_b_ensemble.json", indent=1)
        print("b8_ensemble", res)
    write_table()
