"""Test structural exposure and allele mutational accessibility as third terms."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402
from evoworld.structure import build_contact_map  # noqa: E402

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

# Structural exposure: fewer contacts -> more exposed.
_, contact = build_contact_map(os.path.join(ROOT, "data", "structures",
                                            "6m0j.pdb"),
                               p_start, 531, cutoff=8.0)
contact_number = contact.sum(-1)
exposure = 1 - contact_number / np.nanmax(contact_number)
# Allele mutational accessibility from the mutation matrix (off-diagonal rate).
q = torch.full((n_amino,), config["dynamics"]["mutation_rate"]).numpy()
mut_access = np.broadcast_to(q.reshape(1, -1), (n_sites, n_amino))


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
    exp_b = np.broadcast_to(exposure.reshape(-1, 1), (n_sites, n_amino))
    wt = present.argmax(-1)
    for s in range(n_sites):
        for a in range(n_amino):
            if a == wt[s] or present[s, a] >= RARE:
                continue
            rows.append([z(fit)[s, a], z(acc)[s, a],
                         z(exp_b)[s, a], z(mut_access)[s, a]])
            labels.append(int(future[s, a] >= FIXED))
x = np.array(rows)
y = np.array(labels)
combos = {"fit+acc": (1, 1, 0, 0),
          "fit+struct": (1, 0, 1, 0),
          "fit+acc+struct": (1, 1, 1, 0),
          "fit+acc+mut": (1, 1, 0, 1),
          "all": (1, 1, 1, 1)}
for name, w in combos.items():
    score = sum(w[i] * x[:, i] for i in range(4))
    print(f"{name:16s} AUC = {roc_auc_score(y, score):.4f}")
print("struct-vs-hist accessibility corr:",
      round(np.corrcoef(exposure,
                        [1 - panel[6:19, s, panel[6, s].argmax()].mean()
                         for s in range(n_sites)])[0, 1], 3))
