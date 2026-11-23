"""Walk-forward test of epistasis-corrected mechanism scores."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mechanism_fitness import build_effect_arrays, _standardize  # noqa: E402

HORIZON, RARE, FIXED = 6, 0.15, 0.5
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].numpy()
totals = blob["totals"]
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites = len(reference)

bind, expr, escape = build_effect_arrays(
    ROOT, n_sites, config["n_amino"], p_start)
bind_s, expr_s, esc_s = (_standardize(bind), _standardize(expr),
                         _standardize(escape))
epi = np.load(os.path.join(ROOT, "data", "processed", "epistasis.npz"))
bg_sites, e_bind, e_expr = epi["bg_sites"], epi["e_bind"], epi["e_expr"]


def corrected(present):
    """Apply background-activated pairwise epistasis to bind/expr arrays."""
    b2, e2 = bind_s.copy(), expr_s.copy()
    for j, bp in enumerate(bg_sites):
        bp_local = bp - p_start
        wt = np.argmax(present[bp_local])
        mut_mass = 1 - present[bp_local, wt]
        if mut_mass > 0:
            b2 += mut_mass * e_bind[j].reshape(-1, 1)
            e2 += mut_mass * e_expr[j].reshape(-1, 1)
    return b2, e2


def collect(use_epi):
    ys, scores = [], []
    for cut in range(18, panel.shape[0] - HORIZON, 6):
        present = panel[cut]
        future = panel[min(cut + HORIZON, panel.shape[0] - 1)]
        if use_epi:
            b2, e2 = corrected(present)
            score = 0.4 * b2 + 0.3 * e2 + 0.3 * esc_s
        else:
            score = 0.4 * bind_s + 0.3 * expr_s + 0.3 * esc_s
        wt = present.argmax(-1)
        for site in range(n_sites):
            for allele in range(20):
                if allele == wt[site] or present[site, allele] >= RARE:
                    continue
                ys.append(int(future[site, allele] >= FIXED))
                scores.append(score[site, allele])
    return np.array(ys), np.array(scores)


for use_epi in (False, True):
    y, s = collect(use_epi)
    label = "epistasis" if use_epi else "independent"
    print(f"{label:12s} events={int(y.sum())} AUC={roc_auc_score(y, s):.4f} "
          f"AP={average_precision_score(y, s):.4f}")
