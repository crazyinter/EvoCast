"""Mechanism rollout trajectories from each mutation's first-observed cut."""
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
from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    data = EvoWorldData(ROOT, config)
    score, _ = mechanism_fitness(
        ROOT, data.n_sites, config["n_amino"],
        config["position_start"])
    fitness = torch.tensor(score, dtype=torch.float32, device=device)
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], 20, device)
    temperature = config["model"]["temperature"]
    panel = data.panel
    dates = data.dates.numpy()

    targets = [("N501Y", 501, "Y"), ("L452R", 452, "R"),
               ("T478K", 478, "K"), ("E484K", 484, "K")]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7))
    for ax, (name, pos, aa) in zip(axes.flat, targets):
        site = pos - config["position_start"]
        ai = AA_ORDER.index(aa)
        # First bin where the mutant is observable.
        observed_series = panel[:, site, ai].numpy()
        first = next((t for t in range(len(observed_series))
                      if observed_series[t] > 0), 2)
        cur = panel[first].to(device)
        pred = [cur[site, ai].item()]
        with torch.no_grad():
            for _ in range(panel.shape[0] - first - 1):
                cur = mutation_step(
                    selection_step(cur, fitness, temperature), q)
                pred.append(cur[site, ai].item())
        pred = np.array(pred)
        future_dates = dates[first:]
        ax.plot(dates, observed_series, "o-", color="#1f77b4", ms=4,
                label="Observed")
        ax.plot(future_dates, pred, "--", color="#d62728", lw=2,
                label="Mechanism rollout (blind)")
        ax.axvline(dates[first], color="grey", ls=":", lw=1)
        ax.set_title(name)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("Time (decimal year)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency")
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "figures",
                       "fig2_mechanism_traj.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
