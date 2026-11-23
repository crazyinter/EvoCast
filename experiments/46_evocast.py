"""EvoCast: leakage-free hierarchical fixation-probability model."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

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
FEATURES = ["bind", "expr", "escape", "access", "momentum",
            "epi_b", "epi_e", "cur_freq"]


def cut_data(cut):
    present, future = panel[cut], panel[min(cut + HORIZON,
                                            panel.shape[0] - 1)]
    hist = panel[max(0, cut - 12):cut + 1]
    wt0 = hist[0].argmax(-1)
    access = np.array([1 - hist[:, s, wt0[s]].mean() for s in range(n_sites)])
    # Momentum: recent 6-bin allele slope.
    recent = panel[max(0, cut - 6):cut + 1]
    tt = np.arange(recent.shape[0])
    momentum = np.zeros((n_sites, n_amino))
    for s in range(n_sites):
        for a in range(n_amino):
            momentum[s, a] = np.polyfit(tt, recent[:, s, a], 1)[0]
    # Epistasis correction at this cut.
    b2, e2 = bind.copy(), expr.copy()
    for j, bp in enumerate(bg_sites):
        bp_local = bp - p_start
        wtp = present[bp_local].argmax()
        mut_mass = 1 - present[bp_local, wtp]
        b2 += mut_mass * e_bind[j].reshape(-1, 1)
        e2 += mut_mass * e_expr[j].reshape(-1, 1)
    wt = present.argmax(-1)
    x_rows, y_rows = [], []
    for s in range(n_sites):
        for a in range(n_amino):
            if a == wt[s] or present[s, a] >= RARE:
                continue
            x_rows.append([bind[s, a], expr[s, a], escape[s, a], access[s],
                           momentum[s, a], b2[s, a], e2[s, a],
                           present[s, a]])
            y_rows.append(int(future[s, a] >= FIXED))
    return np.array(x_rows), np.array(y_rows)


# Rolling training: each cut is predicted from a model fit on earlier cuts.
cuts = list(range(6, panel.shape[0] - HORIZON, 3))
train_x, train_y = [], []
test_y, test_p = [], []
for cut in cuts:
    x, y = cut_data(cut)
    if train_x and np.unique(np.concatenate(train_y)).size == 2:
        clf = LogisticRegression(max_iter=500, C=0.5,
                                 class_weight="balanced")
        clf.fit(np.concatenate(train_x), np.concatenate(train_y))
        prob = clf.predict_proba(x)[:, 1]
        test_p.append(prob)
        test_y.append(y)
    train_x.append(x)
    train_y.append(y)

ty = np.concatenate(test_y)
tp = np.concatenate(test_p)
print("test candidates:", len(ty), "events:", int(ty.sum()))
print("EvoCast AUC:", round(roc_auc_score(ty, tp), 4))
print("EvoCast AP:", round(average_precision_score(ty, tp), 4))
print("EvoCast Brier:", round(brier_score_loss(ty, tp), 4))
# Coefficient interpretability from a final full-history fit.
clf = LogisticRegression(max_iter=500, C=0.5).fit(
    np.concatenate(train_x), np.concatenate(train_y))
for name, c in zip(FEATURES, clf.coef_[0]):
    print(f"  coef {name:9s} = {c: .3f}")
