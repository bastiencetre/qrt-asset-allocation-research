"""Reference models. `fit_predict` returns a score whose sign is the prediction."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LGBM_PARAMS = {
    "objective": "mse",
    "metric": "mse",
    "num_threads": 8,  # 50 in the official notebook; this machine has 12 cores
    "seed": 42,
    "verbosity": -1,
    "learning_rate": 1e-2,
    "max_depth": 3,
}
LGBM_ROUNDS = 500


def ridge(x_tr: pd.DataFrame, y_tr, x_va: pd.DataFrame) -> np.ndarray:
    """Official ridge: alpha=1 on unscaled features, missing values set to 0."""
    return Ridge(alpha=1).fit(x_tr.fillna(0).to_numpy(), y_tr).predict(x_va.fillna(0).to_numpy())


def ridge_scaled(x_tr, y_tr, x_va) -> np.ndarray:
    """Ridge on standardised features, so that the penalty is comparable across columns."""
    model = make_pipeline(StandardScaler(), Ridge(alpha=1000))
    return model.fit(x_tr.fillna(0), y_tr).predict(x_va.fillna(0))


def logistic(x_tr, y_tr, x_va) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(alpha=1000, max_iter=500))
    return model.fit(x_tr.fillna(0), y_tr > 0).decision_function(x_va.fillna(0))


def lightgbm_mse(x_tr, y_tr, x_va) -> np.ndarray:
    """Official LightGBM: squared error on the raw return, then sign."""
    data = lgb.Dataset(x_tr, label=np.asarray(y_tr))
    return lgb.train(LGBM_PARAMS, data, num_boost_round=LGBM_ROUNDS).predict(x_va)


MODELS = {
    "ridge": ridge,
    "ridge_scaled": ridge_scaled,
    "logistic": logistic,
    "lightgbm": lightgbm_mse,
}
