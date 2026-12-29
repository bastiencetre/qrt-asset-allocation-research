"""Finalists after the code review: stricter purge, nested encoding, one Holm family per protocol."""

import json

import numpy as np
import pandas as pd
from run_study_b import logistic

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix, return_cube, shift_similarity
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_test, load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold, walk_forward

d = load_train()
ts, up = d["TS"], (d["target"] > 0).to_numpy()
seg, over = infer_segments(d), overlap_matrix(d)
half = ts.map(seg.set_index("TS").eval("segment * 1000 + position // 126")).to_numpy()
out: dict = {"cross_segment_overlaps": int(sum(
    over.loc[a["TS"], b["TS"]].to_numpy().sum() for i, a in seg.groupby("segment") for j, b in seg.groupby("segment") if i < j))}

# Aggregate train/test exposure in BOTH directions, with a reversed-lag null. No pair is kept.
names = sorted(d["ALLOCATION"].unique())
a, b = return_cube(d, names)[0], return_cube(load_test(), names)[0]
out["test_dates_with_similarity_above_0.5"] = {s: {
    "test_after_train": float((shift_similarity(a, b, s).max(0) > .5).mean()),
    "test_before_train": float((shift_similarity(b, a, s).max(1) > .5).mean()),
    "null": float((shift_similarity(a[:, ::-1], b, s).max(0) > .5).mean())} for s in (1, 2, 5, 10, 15)}
print(json.dumps(out, indent=1))

H, V = X.nested_history, X.Variant
M = {"benchmark": V("", ""), "h7": V("", "", fold_features=H),
     "h7_log_loss": V("", "", target=X.sign_target, params={"objective": "binary"}, fold_features=H),
     "logistic": V("", "", features=X.scaled_returns, target=X.sign_target, fit_predict=logistic, fold_features=H)}
protocols = {"block_purged_v2": list(block_kfold(ts, seg, overlap=over)),
             "walk_forward_v2": list(walk_forward(ts, seg, overlap=over)),
             "walk_forward_v2_swapped": list(walk_forward(ts, seg, overlap=over, segment_order=[0, 2, 1]))}
for p, splits in protocols.items():
    s = {k: X.out_of_fold(v, d, splits) for k, v in M.items()}
    s["ensemble"] = np.full(len(d), np.nan)
    for _, va in splits:
        s["ensemble"][va] = sum(s[k][va] / s[k][va].std() for k in ("h7", "h7_log_loss", "logistic"))
    ok = ~np.isnan(s["h7"])
    hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
    hit["momentum_1d"] = ((d["RET_1"] > 0).to_numpy() == up)[ok]
    fam = ["h7", "logistic", "ensemble"]
    day = {k: paired_comparison(hit[k], hit["benchmark"], ts[ok]) for k in fam}
    ph = dict(zip(fam, holm([day[k]["p_value"] for k in fam])))
    out[p] = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
    for k in fam:
        wide = paired_comparison(hit[k], hit["benchmark"], half[ok])
        out[p][k] |= {"vs_benchmark": day[k], "p_holm": ph[k], "vs_benchmark_half_year_clusters": wide}
    out[p]["ensemble"]["vs_h7"] = paired_comparison(hit["ensemble"], hit["h7"], ts[ok])
    out[p]["ensemble"]["vs_momentum"] = paired_comparison(hit["ensemble"], hit["momentum_1d"], ts[ok])
    for k, r in out[p].items():
        v = r.get("vs_benchmark")
        print(f"{p:24s}{k:12s}{r['acc']*100:.2f}" + (f" {v['diff']*100:+.2f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] holm {r['p_holm']:.3f} p_half {r['vs_benchmark_half_year_clusters']['p_value']:.3f}" if v else ""), flush=True)
        if v:
            log_experiment({"study": "finalists_corrected", "hypothesis": "The finalist beats the benchmark after the review fixes.",
                "features": "benchmark_53 + nested allocation history", "model": k, "protocol": p, "params": {"official_trees": True, "logistic_alpha": 1000},
                "seed": SEED, "fold_scores": [float((((s[k] > 0) == up)[va]).mean()) for _, va in splits],
                "pooled_accuracy": r["acc"], "se_cluster": r["se_cluster"], "conclusion": f"{r['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs benchmark (Holm p={r['p_holm']:.3f})",
                "limitations": "Not a fresh test: finalists were chosen before these fixes and the walk-forward period had been seen.",
                "decision": "keep" if v["diff"] > 0 and r["p_holm"] < .05 else "inconclusive"})
    v = out[p]["ensemble"]["vs_momentum"]
    print("   ensemble vs h7", round(out[p]["ensemble"]["vs_h7"]["diff"] * 100, 3), round(out[p]["ensemble"]["vs_h7"]["p_value"], 3), "| vs momentum", round(v["diff"] * 100, 3), round(v["p_value"], 4))
(RESULTS / "finalists_corrected.json").write_text(json.dumps(out, indent=1, default=float))
write_table()
