"""Compare ESM-2 35M and 150M as third factors on the blind set."""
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

HORIZON, RARE = 6, 0.15
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].numpy()
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
fit, _ = mechanism_fitness(ROOT, n_sites, n_amino,
                           config["position_start"])
esm35 = np.load(os.path.join(ROOT, "data", "processed",
                             "esm2_zeroshot.npz"))["scores"]
esm150 = np.load(os.path.join(ROOT, "data", "processed",
                              "esm2_t30_zeroshot.npz"))["scores"]


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


data = {"y": [], "fit": [], "acc": [], "e35": [], "e150": []}
for cut in range(18, panel.shape[0] - HORIZON, 6):
    present, future = panel[cut], panel[min(cut + HORIZON,
                                            panel.shape[0] - 1)]
    history = panel[max(0, cut - 12):cut + 1]
    acc_b = np.broadcast_to(accessibility(history).reshape(-1, 1),
                            (n_sites, n_amino))
    zf, za, ze35, ze150 = z(fit), z(acc_b), z(esm35), z(esm150)
    wt = present.argmax(-1)
    for s in range(n_sites):
        for a in range(n_amino):
            if a == wt[s] or present[s, a] >= RARE:
                continue
            data["y"].append(int(future[s, a] >= 0.5))
            data["fit"].append(zf[s, a])
            data["acc"].append(za[s, a])
            data["e35"].append(ze35[s, a])
            data["e150"].append(ze150[s, a])
y = np.array(data["y"])
f = np.array(data["fit"])
a = np.array(data["acc"])
e35 = np.array(data["e35"])
e150 = np.array(data["e150"])
print("35M-only AUC:", round(roc_auc_score(y, e35), 4),
      " 150M-only AUC:", round(roc_auc_score(y, e150), 4))
print("corr 150 vs fit:", round(np.corrcoef(e150, f)[0, 1], 3),
      " 150 vs acc:", round(np.corrcoef(e150, a)[0, 1], 3))
print("fit+acc:", round(roc_auc_score(y, f + a), 4))
print("fit+acc+150:", round(roc_auc_score(y, f + a + e150), 4))
# Weighted blend search to confirm no positive weight helps.
for w in (0.25, 0.5, 1.0):
    print(f"fit+acc+{w}*150:",
          round(roc_auc_score(y, f + a + w * e150), 4))
