"""Figure: longitudinal frequency trajectories (observed vs predicted)."""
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

from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.fitness_model import FitnessModel  # noqa: E402
from evoworld.trainer import TimeEnvironment  # noqa: E402


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    data = EvoWorldData(ROOT, config)
    model = FitnessModel(config, data.n_sites).to(device)
    env_net = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
    ckpt = torch.load(os.path.join(ROOT, "checkpoints", "evoworld_full.pt"),
                      map_location=device)
    model.load_state_dict(ckpt["model"])
    env_net.load_state_dict(ckpt["environment"])
    model.eval()
    env_net.eval()

    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], 20, device)
    dates_norm = ((data.dates - data.dates.mean()) / data.dates.std()
                  ).to(device)
    n_time = data.panel.shape[0]
    start = 2
    current = data.panel[start].to(device)
    pred_states = [current.detach().cpu().numpy()]
    with torch.no_grad():
        for h in range(n_time - start - 1):
            d = dates_norm[start + 1 + h]
            f = model(data.seq_onehot.to(device), env_net(d),
                      data.contact.to(device))
            current = mutation_step(
                selection_step(current, f,
                               config["model"]["temperature"]), q)
            pred_states.append(current.cpu().numpy())
    pred_states = np.stack(pred_states, 0)
    observed = data.panel.numpy()
    dec_dates = data.dates.numpy()

    from evoworld.amino import AA_ORDER
    targets = [("N501Y", 501, "Y"), ("E484K", 484, "K"),
               ("L452R", 452, "R"), ("T478K", 478, "K")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (name, pos, aa) in zip(axes.flat, targets):
        site = pos - config["position_start"]
        ai = AA_ORDER.index(aa)
        obs_series = observed[start:, site, ai]
        pred_series = pred_states[:, site, ai]
        ax.plot(dec_dates[start:], obs_series, "o-", color="#1f77b4",
                ms=4, label="Observed")
        ax.plot(dec_dates[start:], pred_series, "--", color="#d62728",
                lw=2, label="EvoWorld forecast")
        ax.set_title(name)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("Time (decimal year)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency")
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "figures", "fig2_longitudinal.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
