"""Mechanism-driven differentiable rollout under a constant environment."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.baselines import linear_trend_forecast, persistence_forecast  # noqa: E402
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

    horizon = 6
    cut_points = list(range(8, data.panel.shape[0] - horizon, 4))
    y = []
    collected = {"rollout": [], "static": [], "linear": [],
                 "persistence": []}
    for k in cut_points:
        cur = data.panel[k].to(device)
        with torch.no_grad():
            for _ in range(horizon):
                cur = mutation_step(
                    selection_step(cur, fitness, temperature), q)
        rollout_pred = cur.cpu().numpy()
        lin_pred = linear_trend_forecast(data.panel, k, horizon)[-1].numpy()
        persist_pred = persistence_forecast(
            data.panel, k, horizon)[-1].numpy()
        present = data.panel[k].numpy()
        future = data.panel[min(k + horizon, data.panel.shape[0] - 1)].numpy()
        wildtype = np.argmax(present, -1)
        for site in range(data.n_sites):
            for allele in range(20):
                if allele == wildtype[site] or present[site, allele] >= 0.15:
                    continue
                y.append(int(future[site, allele] >= 0.5))
                collected["rollout"].append(rollout_pred[site, allele])
                collected["static"].append(score[site, allele])
                collected["linear"].append(lin_pred[site, allele])
                collected["persistence"].append(persist_pred[site, allele])
    y = np.array(y)
    print("candidates:", len(y), "events:", int(y.sum()))
    rows = []
    for method in ["rollout", "static", "linear", "persistence"]:
        auc = round(float(roc_auc_score(y, np.array(collected[method]))), 4)
        rows.append({"method": method, "blind_auc": auc})
        print(method, "walk-forward AUC:", auc)
    pd.DataFrame(rows).to_csv(os.path.join(
        ROOT, "results", "tables", "mechanism_rollout.csv"), index=False)


if __name__ == "__main__":
    main()
