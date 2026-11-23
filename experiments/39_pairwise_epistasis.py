"""Pairwise site-interaction epistasis with a correct (bp, q) design matrix."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vs = pd.read_csv(os.path.join(ROOT, "data", "raw", "rbd_variants",
                              "final_variant_scores.csv"))
p_start = json.load(open(os.path.join(ROOT, "configs",
                                      "config.json")))["position_start"]
BACKGROUND_MUTS = {
    "Wuhan-Hu-1": set(),
    "N501Y": {501},
    "E484K": {484},
    "Beta": {417, 484, 501},
    "Delta": {452, 478},
}
# Distinct background sites define the interaction rows.
bg_sites = sorted({p for s in BACKGROUND_MUTS.values() for p in s})
col_index = [(bp, q) for bp in bg_sites for q in range(201)]
col_lookup = {pair: j for j, pair in enumerate(col_index)}
n_sites = 201


def build(target):
    base = vs[vs.target == "Wuhan-Hu-1"].set_index(
        ["position", "mutant"])[target]
    backgrounds, feats, labels = [], [], []
    for tgt in BACKGROUND_MUTS:
        bg_local = {p - p_start for p in BACKGROUND_MUTS[tgt]}
        for r in vs[vs.target == tgt].itertuples():
            q = r.position - p_start
            key = (r.position, r.mutant)
            if key not in base.index:
                continue
            value, baseline = getattr(r, target), base[key]
            if not np.isfinite(value) or not np.isfinite(baseline):
                continue
            feature = np.zeros(len(col_index))
            for bp in bg_local:
                feature[col_lookup[(bp + p_start, q)]] = 1.0
            feats.append(feature)
            labels.append(value - baseline)
            backgrounds.append(tgt)
    return np.array(backgrounds), np.array(feats), np.array(labels)


def ridge(x, y, lam):
    return np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)


for target in ["delta_bind", "delta_expr"]:
    bgs, x, y = build(target)
    ind, epi, corrs = [], [], []
    for held in BACKGROUND_MUTS:
        te = bgs == held
        tr = ~te
        ind.append(np.mean(y[te] ** 2))
        if tr.sum() and x[tr].shape[1]:
            coef = ridge(x[tr], y[tr], 1.0)
            pred = x[te] @ coef
            epi.append(np.mean((y[te] - pred) ** 2))
            if np.std(pred) > 0:
                corrs.append(np.corrcoef(pred, y[te])[0, 1])
    print(f"=== {target} ===")
    print("independent RMSE:", round(np.sqrt(np.mean(ind)), 4))
    print("pairwise epistasis RMSE:", round(np.sqrt(np.mean(epi)), 4))
    print("held-out correlations:", [round(c, 3) for c in corrs])
