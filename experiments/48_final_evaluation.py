"""Final leakage-free evaluation with bootstrap CI and paired significance."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.evocast import EvoCastModel, accessibility  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

HORIZON, RARE, FIXED, N_BOOT = 6, 0.15, 0.5, 2000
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


def method_scores(history, present):
    acc = accessibility(history)
    acc_b = np.broadcast_to(acc.reshape(-1, 1),
                            (n_sites, n_amino))
    seen = history.mean(0)
    diss = 1 - seen / seen.max()
    return {
        "evocast": z(fit) + z(acc_b),
        "evescape": z(fit) + z(acc_b) + z(diss),
        "fitness": z(fit),
        "persistence": present,
    }


store = {m: {"y": [], "s": []} for m in
         ["evocast", "evescape", "fitness", "persistence"]}
for cut in range(18, panel.shape[0] - HORIZON, 6):
    present, future = panel[cut], panel[min(cut + HORIZON,
                                            panel.shape[0] - 1)]
    history = panel[max(0, cut - 12):cut + 1]
    scores = method_scores(history, present)
    wt = present.argmax(-1)
    keys, y = [], []
    for s in range(n_sites):
        for a in range(n_amino):
            if a == wt[s] or present[s, a] >= RARE:
                continue
            keys.append((s, a))
            y.append(int(future[s, a] >= FIXED))
    y = np.array(y)
    for m in store:
        store[m]["y"].append(y)
        store[m]["s"].append(np.array([scores[m][s, a] for s, a in keys]))

flat = {}
for m in store:
    flat[m] = (np.concatenate(store[m]["y"]), np.concatenate(store[m]["s"]))
y_all = flat["evocast"][0]
rng = np.random.default_rng(0)
n = len(y_all)


def auc_ci(y, s):
    point = roc_auc_score(y, s)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if np.unique(y[idx]).size == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


results = {}
for m in flat:
    y, s = flat[m]
    point, lo, hi = auc_ci(y, s)
    ap = average_precision_score(y, s)
    results[m] = (point, lo, hi, ap)
    print(f"{m:10s} AUC={point:.4f} CI=({lo:.4f},{hi:.4f}) AP={ap:.4f}")

# Paired bootstrap: EvoCast superiority over each baseline.
print("\npaired EvoCast superiority (fraction of bootstrap with delta>0):")
for m in ["evescape", "fitness", "persistence"]:
    wins, delta = 0, []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if np.unique(y_all[idx]).size < 2:
            continue
        d = roc_auc_score(y_all[idx], flat["evocast"][1][idx]) - roc_auc_score(
            y_all[idx], flat[m][1][idx])
        delta.append(d)
        wins += int(d > 0)
    print(f"  vs {m:10s} meanDelta={np.mean(delta):.4f} "
          f"P(delta>0)={wins/len(delta):.3f}")

import pandas as pd
pd.DataFrame([{"method": m, "auc": results[m][0], "ci_low": results[m][1],
               "ci_high": results[m][2], "ap": results[m][3]}
              for m in results]).to_csv(os.path.join(
    ROOT, "results", "tables", "final_blind_comparison.csv"), index=False)
print("saved final comparison")
