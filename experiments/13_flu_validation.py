"""Cross-virus continuous-frequency foresight on influenza H3N2 HA1."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.fitness_model import FitnessModel  # noqa: E402
from evoworld.flu_data import build_flu_panel  # noqa: E402
from evoworld.trainer import TimeEnvironment  # noqa: E402


def reference_onehot(reference, positions):
    onehot = torch.zeros(len(positions), 20)
    for i, pos in enumerate(positions):
        aa = reference[pos]
        if aa is not None and aa in AA_ORDER:
            onehot[i, AA_ORDER.index(aa)] = 1.0
        else:
            onehot[i] = 1.0 / 20.0
    return onehot


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    path = os.path.join(ROOT, "data", "raw",
                        "flu_seasonal_h3n2_ha_6y.json")
    panel, dates, positions, reference = build_flu_panel(path, bin_months=6)
    n_sites = len(positions)
    seq_onehot = reference_onehot(reference, positions).to(device)
    contact = torch.zeros(n_sites, n_sites, device=device)
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], 20, device)
    d_mean, d_std = float(dates.mean()), float(dates.std())

    # Train on the first 60% of bins, evaluate continuous forecasts after.
    split = int(0.6 * panel.shape[0])
    model = FitnessModel(config, n_sites).to(device)
    environment = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
    params = list(model.parameters()) + list(environment.parameters())
    optimizer = torch.optim.Adam(params, lr=config["training"]["lr"],
                                 weight_decay=config["training"]["weight_decay"])
    for _ in range(150):
        total = 0.0
        for t in range(split - 1):
            d_norm = torch.tensor((float(dates[t + 1]) - d_mean) / d_std,
                                  device=device)
            fitness = model(seq_onehot, environment(d_norm), contact)
            current = mutation_step(
                selection_step(panel[t].to(device), fitness,
                               config["model"]["temperature"]), q)
            obs = panel[t + 1].to(device)
            alpha = config["dynamics"]["observation_alpha"]
            total = total + (torch.lgamma(alpha * current + 1).sum()
                             - alpha * (current * (obs + 1e-8).log()).sum())
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, config["training"]["grad_clip"])
        optimizer.step()

    model.eval()
    environment.eval()
    horizons = [1, 2, 4]
    rows = []
    with torch.no_grad():
        for horizon in horizons:
            model_err, persist_err, model_obs, model_pred = [], [], [], []
            for start in range(split, panel.shape[0] - horizon):
                cur = panel[start].to(device)
                for h in range(horizon):
                    d_norm = torch.tensor(
                        (float(dates[min(start + 1 + h, len(dates) - 1)])
                         - d_mean) / d_std, device=device)
                    fitness = model(seq_onehot, environment(d_norm), contact)
                    cur = mutation_step(
                        selection_step(cur, fitness,
                                       config["model"]["temperature"]), q)
                target = panel[start + horizon].to(device)
                model_err.append(float(((cur - target) ** 2).mean()))
                persist_err.append(float(((panel[start].to(device) - target)
                                          ** 2).mean()))
                model_obs.append(target.cpu().numpy().flatten())
                model_pred.append(cur.cpu().numpy().flatten())
            model_obs = np.concatenate(model_obs)
            model_pred = np.concatenate(model_pred)
            pearson = np.corrcoef(model_pred, model_obs)[0, 1]
            rows.append({
                "horizon_bins": horizon,
                "model_rmse": round(float(np.sqrt(np.mean(model_err))), 4),
                "persistence_rmse": round(float(np.sqrt(np.mean(persist_err))), 4),
                "model_pearson": round(float(pearson), 4)})
            print(json.dumps(rows[-1]))
    pd.DataFrame(rows).to_csv(os.path.join(
        ROOT, "results", "tables", "flu_validation.csv"), index=False)


if __name__ == "__main__":
    main()
