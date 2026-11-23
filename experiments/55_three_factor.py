"""Three-source factorisation: mechanism, accessibility and ESM-2."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.evocast import accessibility  # noqa: E402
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
esm = np.load(os.path.join(ROOT, "data", "processed",
                           "esm2_zeroshot.npz"))["scores"]


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


store = {"fit": [], "acc": [], "esm": []}
ys = []
for cut in range(18, panel.shape[0] - HORIZON, 6):
    present, future = panel[cut], panel[min(cut + HORIZON,
                                            panel.shape[0] - 1)]
    history = panel[max(0, cut - 12):cut + 1]
    acc = accessibility(history)
    acc_b = np.broadcast_to(acc.reshape(-1, 1), (n_sites, n_amino))
    # Standardise within the cut on the full 2D arrays, matching script 48.
    zf, za, ze = z(fit), z(acc_b), z(esm)
    wt = present.argmax(-1)
    for s in range(n_sites):
        for a in range(n_amino):
            if a == wt[s] or present[s, a] >= RARE:
                continue
            ys.append(int(future[s, a] >= FIXED))
            store["fit"].append(zf[s, a])
            store["acc"].append(za[s, a])
            store["esm"].append(ze[s, a])
y = np.array(ys)
f, a, e = (np.array(store["fit"]), np.array(store["acc"]),
           np.array(store["esm"]))
print("candidates:", len(y), "events:", int(y.sum()))
print("corr fit-acc:", round(np.corrcoef(f, a)[0, 1], 3),
      "fit-esm:", round(np.corrcoef(f, e)[0, 1], 3),
      "acc-esm:", round(np.corrcoef(a, e)[0, 1], 3))
combos = {"esm only": (0, 0, 1), "fit+acc": (1, 1, 0),
          "fit+esm": (1, 0, 1), "acc+esm": (0, 1, 1),
          "fit+acc+esm": (1, 1, 1)}
for name, (wf, wa, we) in combos.items():
    score = wf * f + wa * a + we * e
    print(f"{name:12s} AUC = {roc_auc_score(y, score):.4f}")
