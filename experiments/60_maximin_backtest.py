"""Maximin prospective backtest: the best-retained antibody defines protection."""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.evocast import accessibility  # noqa: E402
from evoworld.intervention import antibody_profile  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
blob = torch_load = __import__("torch").load(os.path.join(
    ROOT, "data", "processed", "alltime_panel.pt"), weights_only=False)
panel, dates = blob["panel"].numpy(), blob["dates"]
cut22 = int(np.argmin(np.abs(np.array(dates) - 2022.95)))
present22, wt22 = panel[cut22], panel[cut22].argmax(-1)
real_events = [(s, a) for s in range(n_sites) for a in range(n_amino)
               if a != wt22[s] and AA_ORDER[a] != reference[s]
               and present22[s, a] < 0.15
               and panel[cut22 + 1:, s, a].max() >= 0.5]
real_idx = np.array([s * n_amino + a for s, a in real_events])

escape_df = pd.read_csv(os.path.join(
    ROOT, "data", "raw", "rbd_variants", "escape_data.csv"), low_memory=False)
antibodies = escape_df[escape_df["condition_type"] == "antibody"
                       ]["condition"].unique()
rng = np.random.default_rng(0)
ab_sample = rng.choice(antibodies, size=120, replace=False)
profiles = np.stack([
    antibody_profile(escape_df, c, p_start, n_sites, n_amino)
    .numpy().reshape(-1) for c in ab_sample])
real_mat = profiles[:, real_idx]            # (120, n_real)

# Forecast high-risk states drive the design.
fit, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)
acc_b = np.broadcast_to(accessibility(panel[max(0, cut22 - 12):cut22 + 1])
                        .reshape(-1, 1), (n_sites, n_amino))


def z(a):
    return (a - a.mean()) / (a.std() + 1e-9)


evocast = z(fit) + z(acc_b)
cand = [(s, a) for s in range(n_sites) for a in range(n_amino)
        if a != wt22[s] and present22[s, a] < 0.15
        and AA_ORDER[a] != reference[s]]
pred_idx = np.array([s * n_amino + a for s, a in
                     sorted(cand, key=lambda k: -evocast[k[0], k[1]])[:60]])
pred_mat = profiles[:, pred_idx]


def worst_case(sel, mat):
    # Best retained antibody per event (min escape), then worst over events.
    return mat[sel].min(0).max()


selected = []
for _ in range(9):
    j = min((j for j in range(120) if j not in selected),
            key=lambda j: worst_case(selected + [j], pred_mat))
    selected.append(j)
print("designed 9-antibody cocktail:", [ab_sample[j] for j in selected])


def mean_best_retained(sel, mat):
    return float(mat[sel].min(0).mean())


with __import__("torch").no_grad():
    r9 = mean_best_retained(selected, real_mat)
    r_single = profiles[:, real_idx].min(0).mean()
    r_best_single = min(mean_best_retained([j], real_mat)
                        for j in range(120))
    rrand = []
    for _ in range(200):
        pick = rng.choice(120, 9, replace=False)
        rrand.append(mean_best_retained(list(pick), real_mat))
print("mean best-retained escape on REAL events (lower=better):")
print("  designed9:", round(r9, 4),
      " best single antibody:", round(r_best_single, 4),
      " random9 mean:", round(float(np.mean(rrand)), 4),
      " random9 best:", round(float(np.min(rrand)), 4))
pd.DataFrame({"strategy": ["designed9", "best_single", "random9_mean",
                           "random9_best"],
              "best_retained_escape": [r9, r_best_single,
                                       float(np.mean(rrand)),
                                       float(np.min(rrand))]}).to_csv(
    os.path.join(ROOT, "results", "tables", "design_backtest.csv"), index=False)
