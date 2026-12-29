"""Common bench for one-change-at-a-time experiments."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import RESULTS, RET, SEED, VOL
from .evaluation import cluster_accuracy, holm, paired_comparison, sign_flip_test
from .features import benchmark_features
from .models import LGBM_PARAMS, LGBM_ROUNDS
from .tracking import log_experiment

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


def trailing_vol(d: pd.DataFrame) -> pd.Series:
    """20-day standard deviation of past returns, known at prediction time."""
    return d[RET].std(axis=1).clip(lower=1e-6)


def raw_target(d: pd.DataFrame) -> np.ndarray:
    return d["target"].to_numpy()


def vol_scaled_target(d: pd.DataFrame) -> np.ndarray:
    """Target in units of trailing volatility, clipped at 5 to bound single rows."""
    return (d["target"] / trailing_vol(d)).clip(-5, 5).to_numpy()


def sign_target(d: pd.DataFrame) -> np.ndarray:
    return (d["target"] > 0).astype(float).to_numpy()


def lgbm(x_tr, y_tr, x_va, **over) -> np.ndarray:
    """LightGBM with the official parameters, except those overridden."""
    rounds = over.pop("rounds", LGBM_ROUNDS)
    params = {**LGBM_PARAMS, **over}
    model = lgb.train(params, lgb.Dataset(x_tr, label=y_tr), num_boost_round=rounds)
    score = model.predict(x_va)
    return score - 0.5 if params["objective"] == "binary" else score


@dataclass
class Variant:
    name: str
    hypothesis: str
    features: FeatureFn = benchmark_features
    target: Callable[[pd.DataFrame], np.ndarray] = raw_target
    fit_predict: Callable = lgbm
    params: dict = field(default_factory=dict)
    fold_features: Callable | None = None  # (train_rows, rows) -> extra columns fitted on train only


def out_of_fold(v: Variant, d: pd.DataFrame, splits: list) -> np.ndarray:
    x, y, score = v.features(d), v.target(d), np.full(len(d), np.nan)
    for tr, va in splits:
        x_tr, x_va = x[tr], x[va]
        if v.fold_features:
            encode = getattr(v.fold_features, "encode_train", lambda t: v.fold_features(t, t))
            x_tr = pd.concat([x_tr, encode(d[tr])], axis=1)
            x_va = pd.concat([x_va, v.fold_features(d[tr], d[va])], axis=1)
        score[va] = v.fit_predict(x_tr, y[tr], x_va, **v.params)
    return score


def run_study(
    study: str, parent: Variant, variants: list[Variant], d: pd.DataFrame, splits: list, protocol: str
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score variants against their parent, apply Holm within the study, log everything."""
    up, ts = (d["target"] > 0).to_numpy(), d["TS"].to_numpy()
    scored = np.any([va for _, va in splits], axis=0)
    rows, oof = [], {}
    for v in [parent, *variants]:
        start = time.time()
        oof[v.name] = out_of_fold(v, d, splits)
        hit = (oof[v.name] > 0) == up
        base = (oof[parent.name] > 0) == up
        row = {"name": v.name, **cluster_accuracy(hit[scored], ts[scored]),
               "fold_scores": [float(hit[va].mean()) for _, va in splits],
               "runtime_s": round(time.time() - start, 1), "hypothesis": v.hypothesis}
        if v is not parent:
            row |= {k: val for k, val in paired_comparison(hit[scored], base[scored], ts[scored]).items()
                    if k != "se_cluster"}
            row["p_sign_flip"] = sign_flip_test(hit[scored], base[scored], ts[scored], n_perm=2000)
        rows.append(row)
        print(f"{study} {v.name:28s} {row['acc']*100:.3f}  diff {row.get('diff', 0)*100:+.3f}"
              f" p {row.get('p_value', 1):.3f}  {row['runtime_s']}s", flush=True)
    out = pd.DataFrame(rows)
    out.loc[1:, "p_holm"] = holm(out["p_value"].iloc[1:].to_numpy()) if variants else []
    for v, row in zip([parent, *variants], out.to_dict("records")):
        better = v is not parent and row["diff"] > 0 and row["p_holm"] < 0.05
        worse = v is not parent and row["diff"] < 0 and row["p_holm"] < 0.05
        log_experiment({
            "study": study, "hypothesis": v.hypothesis, "features": v.features.__name__, "model": v.name,
            "protocol": protocol, "params": v.params, "seed": SEED, "fold_scores": row["fold_scores"],
            "pooled_accuracy": row["acc"], "se_cluster": row["se_cluster"], "runtime_s": row["runtime_s"],
            "conclusion": f"{row['acc']*100:.2f}%" + ("" if v is parent else
                          f", {row['diff']*100:+.2f} pt vs {parent.name} (Holm p={row['p_holm']:.3f})"),
            "limitations": "Official tree parameters, no tuning. Inference clustered by date.",
            "decision": "reference" if v is parent else
                        "keep" if better else "reject" if worse else "inconclusive"})
    folder = RESULTS / "oof"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ROW_ID": d["ROW_ID"], **oof}).to_parquet(folder / f"{study}__{protocol}.parquet")
    out.to_json(RESULTS / f"{study}__{protocol}.json", orient="records", indent=1)
    return out, oof


# Feature blocks -------------------------------------------------------------------------------------

def scaled_returns(d: pd.DataFrame) -> pd.DataFrame:
    x, vol = benchmark_features(d), trailing_vol(d)
    cols = RET + [c for c in x if c.startswith("AVERAGE_PERF")]
    return x.assign(**{c: x[c] / vol for c in cols})


def group_context(d: pd.DataFrame) -> pd.DataFrame:
    """Mean of volatility-scaled recent returns over the group and the date, and own deviation."""
    x, vol, new = benchmark_features(d), trailing_vol(d), {}
    for label, z in (("1", d["RET_1"] / vol), ("5", d[RET[:5]].mean(axis=1) / vol)):
        new[f"GROUP_Z_{label}"] = z.groupby([d["TS"], d["GROUP"]]).transform("mean")
        new[f"REL_Z_{label}"] = z - new[f"GROUP_Z_{label}"]
        new[f"RANK_Z_{label}"] = z.groupby(d["TS"]).rank(pct=True)
    return x.assign(**new)


def weekday_proxy(d: pd.DataFrame) -> pd.DataFrame:
    share = d["SIGNED_VOLUME_1"].notna().groupby(d["TS"]).transform("mean")
    return benchmark_features(d).assign(FULL_VOLUME_DAY=(share == 1).astype(float))


def without_volumes(d: pd.DataFrame) -> pd.DataFrame:
    return benchmark_features(d).drop(columns=VOL)


def allocation_history(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Per-allocation drift and lag-1 persistence of scaled returns, shrunk, training dates only."""
    vol = trailing_vol(train)
    z1, zy = (train["RET_1"] / vol).clip(-5, 5), (train["target"] / vol).clip(-5, 5)
    g = pd.DataFrame({"a": train["ALLOCATION"], "zy": zy, "p": z1 * zy}).groupby("a").agg(
        drift=("zy", "mean"), persistence=("p", "mean"), n_d=("zy", "count"), n_p=("p", "count"))
    table = pd.DataFrame({"ALLOC_DRIFT": g["drift"] * g["n_d"] / (g["n_d"] + 500),
                          "ALLOC_PERSISTENCE": g["persistence"] * g["n_p"] / (g["n_p"] + 500)})
    return table.reindex(rows["ALLOCATION"]).set_axis(rows.index)


def nested_history(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """`allocation_history` with a neutral 0 for allocations unseen in training."""
    return allocation_history(train, rows).fillna(0.0)


def _encode_out_of_fold(train: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Training rows are encoded from other dates only, so that no row sees its own target."""
    codes, dates = pd.factorize(train["TS"])
    part = (np.random.default_rng(SEED).permutation(len(dates)) % n_splits)[codes]
    return pd.concat([nested_history(train[part != k], train[part == k]) for k in range(n_splits)]).loc[train.index]


nested_history.encode_train = _encode_out_of_fold
