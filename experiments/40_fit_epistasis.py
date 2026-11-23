"""Fit and save the pairwise site-interaction matrices (fixed DMS, no leakage)."""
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
bg_sites = sorted({p for s in BACKGROUND_MUTS.values() for p in s})
n_sites = 201


def design_target(target):
    base = vs[vs.target == "Wuhan-Hu-1"].set_index(
        ["position", "mutant"])[target]
    rows, labels = [], []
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
            rows.append((bg_local, q))
            labels.append(value - baseline)
    x = np.zeros((len(rows), len(bg_sites), n_sites))
    for i, (bg_local, q) in enumerate(rows):
        for bp in bg_local:
            x[i, bg_sites.index(bp + p_start), q] = 1.0
    x = x.reshape(len(rows), -1)
    y = np.array(labels)
    coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    return coef.reshape(len(bg_sites), n_sites)


e_bind = design_target("delta_bind")
e_expr = design_target("delta_expr")
np.savez(os.path.join(ROOT, "data", "processed", "epistasis.npz"),
         bg_sites=np.array(bg_sites), e_bind=e_bind, e_expr=e_expr,
         p_start=p_start)
print("saved epistasis matrices:", e_bind.shape, e_expr.shape)
print("bg global sites:", bg_sites)
