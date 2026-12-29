"""Fit the final ensemble and H7 on all training rows, write validated files. Never uploads anything."""

import numpy as np
import pandas as pd
from run_study_b import logistic

from qrtlab import experiment as X
from qrtlab.config import RESULTS, SUBMISSIONS
from qrtlab.data import load_sample, load_test, load_train
from qrtlab.submission import build_submission, class_balance, validate_submission

train, test, sample = load_train(), load_test(), load_sample()
H = X.nested_history
h_tr, h_te = H.encode_train(train), H(train, test)


def score(features, target, fit, **params):
    a, b = pd.concat([features(train), h_tr], axis=1), pd.concat([features(test), h_te], axis=1)
    return fit(a, target(train), b, **params)


s = {"h7": score(X.benchmark_features, X.raw_target, X.lgbm),
     "log": score(X.benchmark_features, X.sign_target, X.lgbm, objective="binary"),
     "lin": score(X.scaled_returns, X.sign_target, logistic)}
final = {"ensemble_v1": sum(v / v.std() for v in s.values()), "lgbm_history": s["h7"]}
bench = pd.read_csv(SUBMISSIONS / "benchmark_lgbm.csv")["prediction"].to_numpy()
for name, v in final.items():
    pred = (v > 0).astype(int)
    path = build_submission(test["ROW_ID"], pred, SUBMISSIONS / f"{name}.csv", sample, overwrite=True)
    print(name, class_balance(pred), "errors", validate_submission(path, sample), "same as benchmark", round(float((pred == bench).mean()), 3))

# Economic reading on walk-forward scores: gross return per unit of position, in basis points.
d = train.merge(pd.read_parquet(RESULTS / "oof" / "ensemble_wf.parquet"), on="ROW_ID").dropna(subset=["score"])
g = np.sign(d["score"]) * d["target"] * 1e4
print("gross bp per position-day: ensemble", round(g.mean(), 3), "momentum", round((np.sign(d["RET_1"]) * d["target"] * 1e4).mean(), 3))
