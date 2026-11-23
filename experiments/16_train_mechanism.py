"""Build DMS effect tables and train the mechanism-anchored fitness model."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.dynamics import build_mutation_matrix, gaussian_observation_nll, mutation_step, selection_step  # noqa: E402
from evoworld.mechanism_model import MechanismAnchoredFitness  # noqa: E402


def build_effect_tables(data, config):
    n_sites, n_amino = data.n_sites, config["n_amino"]
    p_start = config["position_start"]
    dms = pd.read_csv(os.path.join(
        ROOT, "data", "processed_ref", "single_dms.csv"))
    tables = {"bind": np.zeros((n_sites, n_amino)),
              "expr": np.zeros((n_sites, n_amino))}
    for row in dms.itertuples():
        site = row.position - p_start
        if not (0 <= site < n_sites) or row.mut_aa not in AA_ORDER:
            continue
        ai = AA_ORDER.index(row.mut_aa)
        if np.isfinite(row.bind):
            tables["bind"][site, ai] = row.bind
        if np.isfinite(row.expr):
            tables["expr"][site, ai] = row.expr
    # Standardise each effect table so the softmax weights share a common scale.
    stacked = []
    for key in ("bind", "expr"):
        t = tables[key]
        stacked.append((t - t.mean()) / (t.std() + 1e-8))
    return torch.tensor(np.stack(stacked, 0), dtype=torch.float32)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    data = EvoWorldData(ROOT, config)
    effect_tables = build_effect_tables(data, config).to(device)
    model = MechanismAnchoredFitness(effect_tables).to(device)
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], 20, device)
    dates_norm = ((data.dates - data.dates.mean()) / data.dates.std()
                  ).to(device)
    panel = data.panel.to(device)
    totals = data.totals.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"],
                                 weight_decay=1e-3)
    for epoch in range(300):
        total_nll = 0.0
        for t in range(panel.shape[0] - 1):
            f = model(dates_norm[t + 1])
            pred = mutation_step(
                selection_step(panel[t], f,
                               config["model"]["temperature"]), q)
            total_nll = total_nll + gaussian_observation_nll(
                pred.unsqueeze(0), panel[t + 1].unsqueeze(0),
                totals[t + 1].view(1, 1, 1)).mean()
        optimizer.zero_grad()
        total_nll.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if epoch % 50 == 0:
            print("epoch", epoch, "nll", round(float(total_nll.item()), 3))

    # Long free rollout from an early cut point.
    start = 2
    current = panel[start]
    with torch.no_grad():
        for h in range(panel.shape[0] - start - 1):
            f = model(dates_norm[start + 1 + h])
            current = mutation_step(
                selection_step(current, f,
                               config["model"]["temperature"]), q)
    final = current.cpu().numpy()
    observed_final = panel[-1].cpu().numpy()
    print("final-rollout frequency correlation:",
          round(float(np.corrcoef(final.flatten(),
                                  observed_final.flatten())[0, 1]), 4))
    torch.save({"model": model.state_dict(),
                "effect_tables": effect_tables.cpu()},
               os.path.join(ROOT, "checkpoints", "mechanism_anchored.pt"))


if __name__ == "__main__":
    main()
