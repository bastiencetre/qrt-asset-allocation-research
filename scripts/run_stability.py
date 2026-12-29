"""Seeds, scaling on the past, and dates needed to confirm the gain. Descriptive, nothing is selected."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import paired_comparison
from qrtlab.models import LGBM_PARAMS, LGBM_ROUNDS
from qrtlab.validation import block_kfold, walk_forward


def encode(train, seed, n_splits=5):
    codes, dates = pd.factorize(train["TS"])
    part = (np.random.default_rng(seed).permutation(len(dates)) % n_splits)[codes]
    return pd.concat([X.nested_history(train[part != k], train[part == k]) for k in range(n_splits)]).loc[train.index]


def members(d, splits, seed, reseed_trees):
    """Out-of-fold scores of the three members, not scaled."""
    bench, scaled, out = X.benchmark_features(d), X.scaled_returns(d), np.full((len(d), 3), np.nan)
    raw, sign = X.raw_target(d), X.sign_target(d)
    trees = {"seed": seed} if reseed_trees else {}
    for tr, va in splits:
        h_tr, h_va = encode(d[tr], seed), X.nested_history(d[tr], d[va])
        a, b = pd.concat([bench[tr], h_tr], axis=1), pd.concat([bench[va], h_va], axis=1)
        for j, (p, y, c) in enumerate((({}, raw, 0), ({"objective": "binary"}, sign, .5))):
            out[va, j] = lgb.train({**LGBM_PARAMS, **p, **trees}, lgb.Dataset(a, label=y[tr]), LGBM_ROUNDS).predict(b) - c
        a, b = pd.concat([scaled[tr], h_tr], axis=1).fillna(0), pd.concat([scaled[va], h_va], axis=1).fillna(0)
        sc = StandardScaler().fit(a)
        out[va, 2] = LogisticRegression(alpha=1000, max_iter=500).fit(sc.transform(a), sign[tr] > .5).decision_function(sc.transform(b))
    return out


def combine(m, splits, previous=False):
    s = np.full(len(m), np.nan)
    for k, (_, va) in enumerate(splits):
        if previous and k == 0:
            continue
        ref = splits[k - 1][1] if previous else va
        s[va] = (m[va] / m[ref].std(axis=0)).sum(axis=1)
    return s


d = load_train()
ts, up = d["TS"], (d["target"] > 0).to_numpy()
seg, over = infer_segments(d), overlap_matrix(d)
out = {}
for name, f in (("block_purged_v2", block_kfold), ("walk_forward_v2", walk_forward)):
    splits = list(f(ts, seg, overlap=over))
    base = X.out_of_fold(X.Variant("", ""), d, splits) > 0
    ok = np.any([va for _, va in splits], axis=0)
    r, signs = [], []
    for seed in (SEED, 1, 2, 3, 4):
        m = members(d, splits, seed, reseed_trees=seed != SEED)
        s = combine(m, splits)
        c = paired_comparison(((s > 0) == up)[ok], (base == up)[ok], ts[ok])
        r.append({"seed": seed, "acc": float(((s > 0) == up)[ok].mean()), "gain": c["diff"], "p_value": c["p_value"]})
        signs.append(s[ok] > 0)
        if seed == SEED:
            first = m
        print(name, r[-1], flush=True)
    out[name] = {"seeds": r, "gain_mean": float(np.mean([x["gain"] for x in r])), "gain_sd": float(np.std([x["gain"] for x in r], ddof=1)),
                 "share_of_signs_that_agree": float(np.mean([(signs[0] == x).mean() for x in signs[1:]]))}
    now, past = combine(first, splits), combine(first, splits, previous=True)
    j = ~np.isnan(past)
    c = paired_comparison(((past > 0) == up)[j], ((now > 0) == up)[j], ts[j])
    g = paired_comparison(((past > 0) == up)[j], (base == up)[j], ts[j])
    out[name]["past_scaling"] = {"vs_current_scaling": c, "vs_benchmark": g, "signs_changed": float(((past > 0) != (now > 0))[j].mean())}
    print(name, "past scaling", c["diff"], "gain vs benchmark", g["diff"], "signs changed", out[name]["past_scaling"]["signs_changed"], flush=True)
    if name == "walk_forward_v2":
        c = paired_comparison(((now > 0) == up)[ok], (base == up)[ok], ts[ok])
        n_dates, z = ts[ok].nunique(), stats.norm.ppf(.975) + stats.norm.ppf(.8)
        need = lambda effect: int(np.ceil(n_dates * (z * c["se_cluster"] / effect) ** 2))  # noqa: E731
        out["dates_needed"] = {"observed_gain": c["diff"], "n": need(c["diff"]), "n_if_gain_is_the_lower_bound": need(c["ci_low"]), "n_if_gain_is_half": need(c["diff"] / 2)}
        print(out["dates_needed"])
(RESULTS / "stability.json").write_text(json.dumps(out, indent=1, default=float))
