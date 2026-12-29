"""Refit the official LightGBM on all training rows and write a validated submission file.

Expected public score: about 0.5079. Never uploads anything.
"""

import hashlib

from qrtlab.config import SUBMISSIONS
from qrtlab.data import load_sample, load_test, load_train
from qrtlab.features import benchmark_features
from qrtlab.models import lightgbm_mse
from qrtlab.submission import build_submission, class_balance, validate_submission

train, test, sample = load_train(), load_test(), load_sample()
score = lightgbm_mse(benchmark_features(train), train["target"], benchmark_features(test))
pred = (score > 0).astype(int)
path = build_submission(test["ROW_ID"], pred, SUBMISSIONS / "benchmark_lgbm.csv", sample, overwrite=True)
print(path, class_balance(pred), "errors:", validate_submission(path, sample),
      "sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
