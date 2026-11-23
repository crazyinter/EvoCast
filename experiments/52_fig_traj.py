"""Mechanism rollout trajectories on the 2020-2026 all-time panel."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].to(device)
dates = blob["dates"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
score, _ = mechanism_fitness(ROOT, len(reference), config["n_amino"],
                             config["position_start"])
fitness = torch.tensor(score, dtype=torch.float32, device=device)
q = build_mutation_matrix(config["dynamics"]["mutation_rate"], 20, device)

targets = [("N501Y", 501, "Y"), ("L452R", 452, "R"),
           ("T478K", 478, "K"), ("E484K", 484, "K"),
           ("F486P", 486, "P"), ("L455S", 455, "S")]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, (name, pos, aa) in zip(axes.flat, targets):
    site = pos - config["position_start"]
    ai = AA_ORDER.index(aa)
    observed = panel[:, site, ai].cpu().numpy()
    first = next((t for t in range(len(observed)) if observed[t] > 0), 2)
    cur = panel[first]
    pred = [cur[site, ai].item()]
    with torch.no_grad():
        for _ in range(panel.shape[0] - first - 1):
            cur = mutation_step(selection_step(cur, fitness), q)
            pred.append(cur[site, ai].item())
    ax.plot(dates, observed, "o-", color="#1f77b4", ms=3.5, label="Observed")
    ax.plot(dates[first:], pred, "--", color="#d62728", lw=2,
            label="Mechanism rollout (blind)")
    ax.axvline(dates[first], color="grey", ls=":", lw=1)
    ax.set_title(name)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
axes[0, 0].legend(frameon=False, fontsize=8.5)
for ax in axes[1]:
    ax.set_xlabel("Time (decimal year)")
for ax in axes[:, 0]:
    ax.set_ylabel("Frequency")
fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig2_mechanism_traj.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
