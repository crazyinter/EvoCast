"""Fair EVEscape-style ranking baseline under the binary walk-forward protocol."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

HORIZON, RARE, FIXED = 6, 0.15, 0.5
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].numpy()
totals = blob["totals"]
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
fit, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


def evescape(history):
    hist = np.asarray(history)
    wt0 = hist[0].argmax(-1)
    acc = np.array([1 - hist[:, s, wt0[s]].mean() for s in range(n_sites)])
    acc = np.broadcast_to(acc.reshape(-1, 1), (n_sites, n_amino)).copy()
    seen = hist.mean(0)
    diss = 1 - seen / seen.max()
    return z(fit) + z(acc) + z(diss)


def collect(score_fn):
    ys, ss = [], []
    for cut in range(18, panel.shape[0] - HORIZON, 6):
        present, future = panel[cut], panel[min(cut + HORIZON,
                                                panel.shape[0] - 1)]
        score = score_fn(panel[max(0, cut - 12):cut + 1])
        wt = present.argmax(-1)
        for site in range(n_sites):
            for allele in range(n_amino):
                if allele == wt[site] or present[site, allele] >= RARE:
                    continue
                ys.append(int(future[site, allele] >= FIXED))
                ss.append(score[site, allele])
    return np.array(ys), np.array(ss)


for name, fn in (("evescape", evescape),
                 ("fitness_only", lambda h: z(fit))):
    y, s = collect(fn)
    print(f"{name:12s} events={int(y.sum())} AUC={roc_auc_score(y, s):.4f} "
          f"AP={average_precision_score(y, s):.4f}")
