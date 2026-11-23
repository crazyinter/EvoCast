"""Leave-one-background-out validation of a sparse pairwise-epistasis model."""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

vs = pd.read_csv(os.path.join(ROOT, "data", "raw", "rbd_variants",
                              "final_variant_scores.csv"))
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]

# Background mutation sets (global positions), relative to Wuhan.
BACKGROUND_MUTS = {
    "Wuhan-Hu-1": set(),
    "N501Y": {501},
    "E484K": {484},
    "Beta": {417, 484, 501},
    "Delta": {452, 478},
}
n_sites = 201
targets = ["delta_bind", "delta_expr"]


def build_design(target):
    """Rows: (background, site, allele). Features: background-site indicators."""
    base = vs[vs.target == "Wuhan-Hu-1"].set_index(
        ["position", "mutant"])[target]
    rows, feats, labels = [], [], []
    for tgt in BACKGROUND_MUTS:
        sub = vs[vs.target == tgt]
        bg_local = {p - p_start for p in BACKGROUND_MUTS[tgt]}
        for r in sub.itertuples():
            site = r.position - p_start
            key = (r.position, r.mutant)
            if key not in base.index:
                continue
            value = getattr(r, target)
            baseline = base[key]
            if not np.isfinite(value) or not np.isfinite(baseline):
                continue
            feature = np.zeros(n_sites)
            for bp in bg_local:
                feature[bp] = 1.0
            feats.append(feature)
            labels.append(value - baseline)
            rows.append((tgt, site))
    return rows, np.array(feats), np.array(labels)


def ridge_fit(x, y, lam):
    dim = x.shape[1]
    return np.linalg.solve(x.T @ x + lam * np.eye(dim), x.T @ y)


for target in targets:
    rows, x, y = build_design(target)
    backgrounds = np.array([r[0] for r in rows])
    independent_err, epistasis_err = [], []
    for held in BACKGROUND_MUTS:
        tr = backgrounds != held
        te = backgrounds == held
        # Independent baseline: background effect is zero.
        independent_err.append(np.mean(y[te] ** 2))
        coef = ridge_fit(x[tr], y[tr], lam=1.0)
        pred = x[te] @ coef
        epistasis_err.append(np.mean((y[te] - pred) ** 2))
    print(f"=== {target} ===")
    print("independent RMSE:", round(np.sqrt(np.mean(independent_err)), 4))
    print("epistasis  RMSE:", round(np.sqrt(np.mean(epistasis_err)), 4))
    # Correlation between predicted and observed background shifts.
    coef_all = ridge_fit(x, y, lam=1.0)
    pred_all = x @ coef_all
    corr = np.corrcoef(pred_all, y)[0, 1]
    print("pred-vs-observed shift correlation:", round(corr, 4))
