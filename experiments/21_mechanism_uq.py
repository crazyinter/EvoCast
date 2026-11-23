"""Uncertainty and calibration within the mechanism-anchored framework."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def ece(p, y, n_bins=8):
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum():
            total += (m.sum() / len(p)) * abs(p[m].mean() - y[m].mean())
    return float(total)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    data = EvoWorldData(ROOT, config)
    _, (bind, expr, esc) = mechanism_fitness(
        ROOT, data.n_sites, config["n_amino"],
        config["position_start"])
    effects = np.stack([bind, expr, esc], 0)
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], 20, device)
    temperature = config["model"]["temperature"]
    rng = np.random.default_rng(0)
    n_scenarios = 20

    horizon = 6
    cut_points = list(range(8, data.panel.shape[0] - horizon, 4))
    y_all, mean_all, var_all = [], [], []
    for k in cut_points:
        present = data.panel[k].numpy()
        future = data.panel[min(k + horizon, data.panel.shape[0] - 1)].numpy()
        wildtype = np.argmax(present, -1)
        scenario_pred = []
        for _ in range(n_scenarios):
            # Weight uncertainty (Dirichlet) + effect measurement noise.
            w = rng.dirichlet((4.0, 3.0, 3.0))
            noise = rng.normal(0, 0.15, effects.shape)
            fit = (w.reshape(-1, 1, 1) * (effects + noise)).sum(0)
            f_tensor = torch.tensor(fit, dtype=torch.float32, device=device)
            cur = data.panel[k].to(device)
            with torch.no_grad():
                for _ in range(horizon):
                    cur = mutation_step(
                        selection_step(cur, f_tensor, temperature), q)
            scenario_pred.append(cur.cpu().numpy())
        scenario_pred = np.stack(scenario_pred, 0)
        for site in range(data.n_sites):
            for allele in range(20):
                if allele == wildtype[site] or present[site, allele] >= 0.15:
                    continue
                samples = scenario_pred[:, site, allele]
                y_all.append(int(future[site, allele] >= 0.5))
                mean_all.append(float(samples.mean()))
                var_all.append(float(samples.var()))

    y_all = np.array(y_all)
    p_all = np.clip(np.array(mean_all), 0, 1)
    var_all = np.array(var_all)
    print("candidates:", len(y_all), "events:", int(y_all.sum()))
    print("Brier:", round(brier(p_all, y_all), 4))
    print("ECE:", round(ece(p_all, y_all), 4))
    print("AUC:", round(float(roc_auc_score(y_all, p_all)), 4))
    print("variance-error correlation:",
          round(float(np.corrcoef(var_all, np.abs(p_all - y_all))[0, 1]), 4))
    pd.DataFrame({"label": y_all, "prob": p_all, "variance": var_all}).to_csv(
        os.path.join(ROOT, "results", "tables", "mechanism_uq.csv"),
        index=False)


if __name__ == "__main__":
    main()
