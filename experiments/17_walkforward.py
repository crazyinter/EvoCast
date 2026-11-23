"""Strict walk-forward blind test: retrain only on data available at each cut."""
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
from evoworld.dynamics import build_mutation_matrix, gaussian_observation_nll, mutation_step, selection_step  # noqa: E402
from evoworld.fitness_model import FitnessModel  # noqa: E402
from evoworld.trainer import TimeEnvironment  # noqa: E402


def train_on_prefix(data, config, device, k, epochs=120):
    model = FitnessModel(config, data.n_sites).to(device)
    env_net = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], 20, device)
    dates_norm = ((data.dates - data.dates.mean()) / data.dates.std()
                  ).to(device)
    panel = data.panel.to(device)
    totals = data.totals.to(device)
    params = list(model.parameters()) + list(env_net.parameters())
    optimizer = torch.optim.Adam(params, lr=config["training"]["lr"],
                                 weight_decay=config["training"]["weight_decay"])
    for _ in range(epochs):
        loss = 0.0
        for t in range(k - 1):
            env = env_net(dates_norm[t + 1])
            f = model(data.seq_onehot.to(device), env,
                      data.contact.to(device))
            pred = mutation_step(
                selection_step(panel[t], f,
                               config["model"]["temperature"]), q)
            loss = loss + gaussian_observation_nll(
                pred.unsqueeze(0), panel[t + 1].unsqueeze(0),
                totals[t + 1].view(1, 1, 1)).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5)
        optimizer.step()
    return model, env_net, q, dates_norm


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    data = EvoWorldData(ROOT, config)
    horizon = 6
    cut_points = list(range(8, data.panel.shape[0] - horizon, 4))
    labels_all = {"model": [], "linear": [], "persistence": []}
    labels_target = []

    for k in cut_points:
        model, env_net, q, dates_norm = train_on_prefix(
            data, config, device, k)
        model.eval()
        env_net.eval()
        panel = data.panel.to(device)
        with torch.no_grad():
            cur = panel[k]
            for h in range(horizon):
                env = env_net(dates_norm[min(k + 1 + h, len(dates_norm) - 1)])
                f = model(data.seq_onehot.to(device), env,
                          data.contact.to(device))
                cur = mutation_step(
                    selection_step(cur, f,
                                   config["model"]["temperature"]), q)
            model_pred = cur.cpu().numpy()
        lin_pred = linear_trend_forecast(
            data.panel, k, horizon)[-1].numpy()
        persist_pred = persistence_forecast(
            data.panel, k, horizon)[-1].numpy()
        present = data.panel[k].numpy()
        future = data.panel[min(k + horizon, data.panel.shape[0] - 1)].numpy()
        wildtype = np.argmax(present, -1)
        for site in range(data.n_sites):
            for allele in range(20):
                if allele == wildtype[site] or present[site, allele] >= 0.15:
                    continue
                labels_target.append(int(future[site, allele] >= 0.5))
                labels_all["model"].append(model_pred[site, allele])
                labels_all["linear"].append(lin_pred[site, allele])
                labels_all["persistence"].append(persist_pred[site, allele])
        print("cut", k, "events so far:", sum(labels_target))

    y = np.array(labels_target)
    print("total candidates:", len(y), "events:", int(y.sum()))
    if y.sum() and y.sum() < len(y):
        for method in ["model", "linear", "persistence"]:
            score = np.array(labels_all[method])
            print(method, "walk-forward AUC:",
                  round(float(roc_auc_score(y, score)), 4))
    pd.DataFrame({"label": y, **{k: v for k, v in labels_all.items()}}).to_csv(
        os.path.join(ROOT, "results", "tables", "walkforward.csv"), index=False)


if __name__ == "__main__":
    main()
