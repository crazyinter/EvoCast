"""Cross-region validation of EvoCast on independent regional trees."""
import json
import os
import sys
from importlib import util

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.evocast import EvoCastModel, accessibility  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

# Reuse the regional panel builder.
spec = util.spec_from_file_location(
    "cross_region", os.path.join(ROOT, "experiments", "11_cross_region.py"))
cr = util.module_from_spec(spec)
spec.loader.exec_module(cr)

config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
fit, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


rows = []
for region in ["north-america", "europe", "asia"]:
    panel, _ = cr.region_panel(region, reference, p_start)
    panel = panel.numpy()
    store = {"evocast": [], "fitness": [], "persistence": []}
    ys = []
    for cut in range(8, panel.shape[0] - 6, 4):
        present, future = panel[cut], panel[min(cut + 6,
                                                panel.shape[0] - 1)]
        history = panel[max(0, cut - 12):cut + 1]
        acc = accessibility(history)
        acc_b = np.broadcast_to(acc.reshape(-1, 1),
                                (n_sites, n_amino))
        scores = {"evocast": z(fit) + z(acc_b),
                  "fitness": z(fit),
                  "persistence": present}
        wt = present.argmax(-1)
        for s in range(n_sites):
            for a in range(n_amino):
                if a == wt[s] or present[s, a] >= 0.15:
                    continue
                ys.append(int(future[s, a] >= 0.5))
                for m in store:
                    store[m].append(scores[m][s, a])
    y = np.array(ys)
    result = {"region": region, "events": int(y.sum()),
              "candidates": len(y)}
    for m in store:
        result[m + "_auc"] = round(roc_auc_score(y, np.array(store[m])), 4)
    rows.append(result)
    print(json.dumps(result))

import pandas as pd
pd.DataFrame(rows).to_csv(os.path.join(
    ROOT, "results", "tables", "evocast_cross_region.csv"), index=False)
