"""Unified leakage-free walk-forward comparison of MEF and baselines."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

torch.set_num_threads(4)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mech_env import MechanismEnvironment  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402
from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402

HORIZON = 6
RARE, FIXED = 0.15, 0.5
CUT_START, CUT_STEP = 18, 6


def candidates_labels(present, future):
    """Return flat (site, allele) candidates that are rare at the cut."""
    wildtype = present.argmax(-1)
    keys, y = [], []
    for site in range(present.shape[0]):
        for allele in range(present.shape[1]):
            if allele == wildtype[site] or present[site, allele] >= RARE:
                continue
            keys.append((site, allele))
            y.append(int(future[site, allele] >= FIXED))
    return keys, np.array(y)


def static_v1_rollout(x, score, q, horizon, temperature=1.0):
    cur = x
    with torch.no_grad():
        for _ in range(horizon):
            cur = mutation_step(selection_step(cur, score, temperature), q)
    return cur


def linear_forecast(history, horizon):
    """Per-allele linear trend over the last bins, extrapolated and clipped."""
    n = history.shape[0]
    t = np.arange(n)
    preds = history[-1].clone().cpu().numpy()
    hist = history.cpu().numpy()
    for site in range(hist.shape[1]):
        for allele in range(hist.shape[2]):
            yv = hist[:, site, allele]
            slope, intercept = np.polyfit(t, yv, 1)
            preds[site, allele] = np.clip(intercept + slope * (n - 1 + horizon),
                                          0, 1)
    return preds


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    reference = open(os.path.join(ROOT, "data", "processed_ref",
                                  "reference_seq.txt")).read().strip()
    p_start = config["position_start"]
    blob = torch.load(os.path.join(ROOT, "data", "processed",
                                   "alltime_panel.pt"), weights_only=False)
    panel = blob["panel"].to(device)
    totals = blob["totals"]
    n_sites, n_amino = len(reference), config["n_amino"]

    v1_score, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)
    v1_score = torch.tensor(v1_score, dtype=torch.float32, device=device)
    q = build_mutation_matrix(config["dynamics"]["mutation_rate"], n_amino, device)

    methods = ["mef", "mef_pfix", "persistence", "linear",
               "v1_static", "v1_rollout"]
    store = {m: {"y": [], "score": []} for m in methods}

    cuts = list(range(CUT_START, panel.shape[0] - HORIZON, CUT_STEP))
    for cut in cuts:
        present = panel[cut].cpu().numpy()
        future = panel[min(cut + HORIZON, panel.shape[0] - 1)].cpu().numpy()
        keys, y = candidates_labels(panel[cut], panel[min(cut + HORIZON,
                                                          panel.shape[0] - 1)])
        if y.sum() == 0:
            continue

        # MEF: refilter using only data up to the cut, then forecast.
        mef = MechanismEnvironment(ROOT, n_sites, n_amino, p_start, device)
        mef.set_mutation_rate(config["dynamics"]["mutation_rate"])
        means = mef.filter(panel[:cut + 1], totals[:cut + 1], grad_steps=15)
        z = means[-1].to(device)
        mef_traj = mef.forecast(panel[cut], z, HORIZON)[-1].cpu().numpy()

        v1_roll = static_v1_rollout(panel[cut], v1_score, q, HORIZON).cpu().numpy()
        lin = linear_forecast(panel[max(0, cut - 12):cut + 1], HORIZON)
        pfix = mef.fixation_probability(z, panel[cut]).cpu().numpy()

        for name, pred in (("mef", mef_traj),
                           ("mef_pfix", pfix),
                           ("persistence", present),
                           ("linear", lin),
                           ("v1_static", v1_score.cpu().numpy()),
                           ("v1_rollout", v1_roll)):
            flat = np.array([pred[s, a] for s, a in keys])
            store[name]["y"].append(y)
            store[name]["score"].append(flat)
        print(f"cut {cut}: events={int(y.sum())} candidates={len(y)}")

    rows = []
    for name in methods:
        y = np.concatenate(store[name]["y"])
        s = np.concatenate(store[name]["score"])
        rows.append({
            "method": name,
            "candidates": len(y),
            "events": int(y.sum()),
            "auc": round(roc_auc_score(y, s), 4),
            "ap": round(average_precision_score(y, s), 4),
        })
    import pandas as pd
    out = os.path.join(ROOT, "results", "tables", "mef_walkforward.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
