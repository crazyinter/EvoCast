"""Ablation of EVEscape components to attribute the 0.86 AUC."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

HORIZON, RARE, FIXED = 6, 0.15, 0.5
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].numpy()
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
fit, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


rows, labels = [], []
for cut in range(18, panel.shape[0] - HORIZON, 6):
    present, future = panel[cut], panel[min(cut + HORIZON,
                                            panel.shape[0] - 1)]
    hist = panel[max(0, cut - 12):cut + 1]
    wt0 = hist[0].argmax(-1)
    acc = np.array([1 - hist[:, s, wt0[s]].mean() for s in range(n_sites)])
    acc = np.broadcast_to(acc.reshape(-1, 1), (n_sites, n_amino))
    seen = hist.mean(0)
    diss = 1 - seen / seen.max()
    zf, za, zd = z(fit), z(acc), z(diss)
    wt = present.argmax(-1)
    for site in range(n_sites):
        for allele in range(n_amino):
            if allele == wt[site] or present[site, allele] >= RARE:
                continue
            rows.append([zf[site, allele], za[site, allele],
                         zd[site, allele]])
            labels.append(int(future[site, allele] >= FIXED))

x = np.array(rows)
y = np.array(labels)
combos = {
    "fit": (1, 0, 0),
    "acc": (0, 1, 0),
    "diss": (0, 0, 1),
    "fit+acc": (1, 1, 0),
    "fit+diss": (1, 0, 1),
    "acc+diss": (0, 1, 1),
    "fit+acc+diss": (1, 1, 1),
}
for name, w in combos.items():
    score = w[0] * x[:, 0] + w[1] * x[:, 1] + w[2] * x[:, 2]
    print(f"{name:14s} AUC = {roc_auc_score(y, score):.4f}")
