"""Final honest backtest: fixed weighted-mean escape metric, accept the result."""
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
import torch
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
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
# Reuse the maximin greedy 9-antibody selection from script 60.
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


def wc(sel):
    return pred_mat[sel].min(0).max()


selected = []
for _ in range(9):
    selected.append(min((j for j in range(120) if j not in selected),
                        key=lambda j: wc(selected + [j])))

# FIXED metric: weighted-mean escape on real events (equal weights within set).
real_mat = profiles[:, real_idx]


def weighted_mean(sel):
    return float(real_mat[sel].mean())


r9 = weighted_mean(selected)
r_best_single = min(weighted_mean([j]) for j in range(120))
r_equal120 = weighted_mean(list(range(120)))
rrand = np.array([weighted_mean(list(rng.choice(120, 9, replace=False)))
                  for _ in range(500)])
print("real events:", len(real_events))
print("weighted-mean escape on REAL events (lower=better):")
print("  designed9:", round(r9, 4),
      " best single:", round(r_best_single, 4),
      " equal120:", round(r_equal120, 4),
      " random9 mean:", round(rrand.mean(), 4),
      " random9 percentile5:", round(np.percentile(rrand, 5), 4))
print("designed rank vs random:", round((rrand < r9).mean(), 3))
pd.DataFrame({"strategy": ["designed9", "best_single", "equal120",
                           "random9_mean"],
              "weighted_mean_escape": [r9, r_best_single, r_equal120,
                                       rrand.mean()]}).to_csv(
    os.path.join(ROOT, "results", "tables", "design_backtest.csv"), index=False)
