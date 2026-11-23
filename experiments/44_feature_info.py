"""Analyse the independent information of every feature under walk-forward."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mechanism_fitness import build_effect_arrays, _standardize  # noqa: E402

HORIZON, RARE, FIXED = 6, 0.15, 0.5
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].numpy()
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
bind, expr, escape = build_effect_arrays(
    ROOT, n_sites, n_amino, p_start)
bind, expr, escape = (_standardize(bind), _standardize(expr),
                      _standardize(escape))
epi = np.load(os.path.join(ROOT, "data", "processed", "epistasis.npz"))
bg_sites, e_bind, e_expr = epi["bg_sites"], epi["e_bind"], epi["e_expr"]


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


rows, labels = [], []
for cut in range(18, panel.shape[0] - HORIZON, 6):
    present, future = panel[cut], panel[min(cut + HORIZON,
                                            panel.shape[0] - 1)]
    hist = panel[max(0, cut - 12):cut + 1]
    wt0 = hist[0].argmax(-1)
    acc = np.array([1 - hist[:, s, wt0[s]].mean() for s in range(n_sites)])
    seen = hist.mean(0)
    diss = 1 - seen / seen.max()
    # Epistasis correction at this cut.
    b2, e2 = bind.copy(), expr.copy()
    for j, bp in enumerate(bg_sites):
        bp_local = bp - p_start
        wtp = present[bp_local].argmax()
        mut_mass = 1 - present[bp_local, wtp]
        b2 += mut_mass * e_bind[j].reshape(-1, 1)
        e2 += mut_mass * e_expr[j].reshape(-1, 1)
    wt = present.argmax(-1)
    for site in range(n_sites):
        for allele in range(n_amino):
            if allele == wt[site] or present[site, allele] >= RARE:
                continue
            rows.append([bind[site, allele], expr[site, allele],
                         escape[site, allele], acc[site], diss[site, allele],
                         b2[site, allele], e2[site, allele],
                         present[site, allele]])
            labels.append(int(future[site, allele] >= FIXED))

x = np.array(rows)
y = np.array(labels)
names = ["bind", "expr", "escape", "accessibility", "dissimilarity",
         "bind_epi", "expr_epi", "current_freq"]
print("candidates:", len(y), "events:", int(y.sum()))
for j, name in enumerate(names):
    auc = roc_auc_score(y, x[:, j])
    print(f"{name:14s} single AUC = {auc:.4f}")
print("\nfeature correlation matrix:")
corr = np.corrcoef(x.T)
for j, name in enumerate(names):
    print(name, np.round(corr[j], 2))
