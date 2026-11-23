"""Blind continuous-frequency forecast comparison (stronger statistical power)."""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

torch.set_num_threads(4)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mech_env import MechanismEnvironment  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402
from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402

HORIZON = 6
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].to(device)
totals = blob["totals"]
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
v1_score, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)
v1_score = torch.tensor(v1_score, dtype=torch.float32, device=device)
q = build_mutation_matrix(config["dynamics"]["mutation_rate"], n_amino, device)


def roll_v1(x, horizon):
    cur = x
    with torch.no_grad():
        for _ in range(horizon):
            cur = mutation_step(selection_step(cur, v1_score), q)
    return cur


def evescape_score(history):
    """EVEscape-style fitness + accessibility + dissimilarity ranking."""
    hist = history.cpu().numpy()
    # Accessibility: per-site historical non-WT mass (how often the site moves).
    wt0 = hist[0].argmax(-1)
    acc = np.array([1 - hist[:, s, wt0[s]].mean() for s in range(n_sites)])
    acc = np.broadcast_to(acc.reshape(-1, 1), (n_sites, n_amino))
    # Dissimilarity: inverse of how often each allele was seen.
    seen = hist.mean(0)
    diss = 1 - seen / seen.max()
    fit = v1_score.cpu().numpy()
    def z(a):
        return (a - a.mean()) / (a.std() + 1e-8)
    return z(fit) + z(acc) + z(diss)


methods = ["mef", "v1_rollout", "evescape", "persistence"]
agg = {m: {"pred": [], "true": []} for m in methods}
for cut in range(18, panel.shape[0] - HORIZON, 6):
    x = panel[cut].to(device)
    future = panel[min(cut + HORIZON, panel.shape[0] - 1)].cpu().numpy()

    mef = MechanismEnvironment(ROOT, n_sites, n_amino, p_start, device)
    mef.set_mutation_rate(config["dynamics"]["mutation_rate"])
    means = mef.filter(panel[:cut + 1], totals[:cut + 1], grad_steps=15)
    mef_pred = mef.forecast(x, means[-1].to(device), HORIZON)[-1].cpu().numpy()

    ev = evescape_score(panel[max(0, cut - 12):cut + 1])
    # Convert the EVEscape ranking to a probability-like frequency via softmax.
    ev_prob = torch.softmax(torch.tensor(ev), dim=-1).numpy()

    preds = {"mef": mef_pred,
             "v1_rollout": roll_v1(x, HORIZON).cpu().numpy(),
             "evescape": ev_prob,
             "persistence": x.cpu().numpy()}
    for m in methods:
        agg[m]["pred"].append(preds[m].ravel())
        agg[m]["true"].append(future.ravel())

print(f"{'method':12s} {'RMSE':>8s} {'Pearson':>8s} {'Spearman':>9s}")
for m in methods:
    p = np.concatenate(agg[m]["pred"])
    t = np.concatenate(agg[m]["true"])
    rmse = np.sqrt(np.mean((p - t) ** 2))
    pear = pearsonr(p, t)[0]
    spear = spearmanr(p, t)[0]
    print(f"{m:12s} {rmse:8.4f} {pear:8.4f} {spear:9.4f}")
