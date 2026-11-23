"""Prospective design backtest: freeze at end-2022, design, evaluate on 2023-2026."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.evocast import accessibility  # noqa: E402
from evoworld.intervention import antibody_profile  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402
from evoworld.mixing import sparsemax  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel, dates = blob["panel"].numpy(), blob["dates"]
fit, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)

# Freeze at the bin closest to end-2022; define the real 2023-2026 events.
cut22 = int(np.argmin(np.abs(np.array(dates) - 2022.95)))
future = panel[min(cut22 + 6, panel.shape[0] - 1)]
present22 = panel[cut22]
wt22 = present22.argmax(-1)
real_events = []
for s in range(n_sites):
    for a in range(n_amino):
        if a != wt22[s] and present22[s, a] < 0.15 and future[s, a] >= 0.5:
            real_events.append((s, a))
print("freeze bin:", cut22, "date:", round(float(dates[cut22]), 2),
      "real future events:", len(real_events))

# Antibody library (standardised escape profiles), flattened.
escape_df = pd.read_csv(os.path.join(
    ROOT, "data", "raw", "rbd_variants", "escape_data.csv"), low_memory=False)
antibodies = escape_df[escape_df["condition_type"] == "antibody"
                       ]["condition"].unique()
rng = np.random.default_rng(0)
ab_sample = rng.choice(antibodies, size=120, replace=False)
library = torch.tensor(np.stack([
    antibody_profile(escape_df, c, p_start, n_sites, n_amino)
    .numpy().flatten() for c in ab_sample]), dtype=torch.float32, device=device)

# Forecast high-risk candidates from 2022 data (EvoCast), then design against them.
history = panel[max(0, cut22 - 12):cut22 + 1]
acc_b = np.broadcast_to(accessibility(history).reshape(-1, 1),
                        (n_sites, n_amino))


def z(a):
    return (a - a.mean()) / (a.std() + 1e-9)


evocast = z(fit) + z(acc_b)
cand_keys = [(s, a) for s in range(n_sites) for a in range(n_amino)
             if a != wt22[s] and present22[s, a] < 0.15]
top_keys = sorted(cand_keys, key=lambda k: -evocast[k[0], k[1]])[:60]
target_idx = torch.tensor([s * n_amino + a for s, a in top_keys],
                          device=device)
target_lib = library[:, target_idx]

logits = torch.nn.Parameter(torch.zeros(120, device=device))
opt = torch.optim.Adam([logits], lr=0.05)
# Minimise predicted escape on forecast high-risk states + concentration penalty.
for _ in range(200):
    opt.zero_grad()
    w = sparsemax(logits)
    pred_escape = torch.matmul(w, target_lib).mean()
    concentration = (w ** 2).sum()
    loss = pred_escape + 0.1 * concentration
    loss.backward()
    opt.step()
w_opt = sparsemax(logits).detach()
chosen = [ab_sample[i] for i in range(120) if float(w_opt[i]) > 1e-4]
print("designed cocktail size:", len(chosen))

# Backtest: mean escape each strategy assigns to the REAL 2023-2026 events.
real_idx = torch.tensor([s * n_amino + a for s, a in real_events],
                        device=device)
real_lib = library[:, real_idx]


def mean_real_escape(w):
    return float(torch.matmul(w, real_lib).mean())


with torch.no_grad():
    r_opt = mean_real_escape(w_opt)
    r_equal = mean_real_escape(torch.full((120,), 1 / 120, device=device))
    r_single = min(mean_real_escape(torch.eye(120, device=device)[j])
                   for j in range(120))
    r_rand = []
    for _ in range(200):
        rw = torch.softmax(torch.randn(120, device=device), dim=0)
        r_rand.append(mean_real_escape(rw))
print("escape on REAL events -> designed:", round(r_opt, 4),
      "equal:", round(r_equal, 4),
      "best single:", round(r_single, 4),
      "random mean:", round(float(np.mean(r_rand)), 4),
      "random best:", round(float(np.min(r_rand)), 4))
pd.DataFrame({"strategy": ["designed", "equal_weight", "best_single",
                           "random_mean", "random_best"],
              "escape_on_real_events": [r_opt, r_equal, r_single,
                                        float(np.mean(r_rand)),
                                        float(np.min(r_rand))]}).to_csv(
    os.path.join(ROOT, "results", "tables", "design_backtest.csv"), index=False)
