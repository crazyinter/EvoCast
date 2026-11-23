"""Mechanism-anchored cross-region blind validation (no frequency training)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

# Reuse the region panel builder from the earlier cross-region experiment.
from importlib import util  # noqa: E402

spec = util.spec_from_file_location(
    "cross_region", os.path.join(ROOT, "experiments", "11_cross_region.py"))
cross_region = util.module_from_spec(spec)
spec.loader.exec_module(cross_region)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    reference = open(os.path.join(ROOT, "data", "processed_ref",
                                  "reference_seq.txt")).read().strip()
    p_start = config["position_start"]
    score, _ = mechanism_fitness(
        ROOT, len(reference), config["n_amino"], p_start)
    fitness = torch.tensor(score, dtype=torch.float32, device=device)
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], 20, device)
    temperature = config["model"]["temperature"]
    horizon = 4

    rows = []
    for region in ["north-america", "europe", "asia"]:
        panel, dates = cross_region.region_panel(region, reference, p_start)
        y, model_score, persist_score = [], [], []
        for start in range(8, panel.shape[0] - horizon, 2):
            cur = panel[start].to(device)
            with torch.no_grad():
                for _ in range(horizon):
                    cur = mutation_step(
                        selection_step(cur, fitness, temperature), q)
            pred = cur.cpu().numpy()
            present = panel[start].numpy()
            future = panel[min(start + horizon, panel.shape[0] - 1)].numpy()
            wildtype = np.argmax(present, -1)
            for site in range(panel.shape[1]):
                for allele in range(20):
                    if allele == wildtype[site] or present[site, allele] >= 0.15:
                        continue
                    y.append(int(future[site, allele] >= 0.5))
                    model_score.append(pred[site, allele])
                    persist_score.append(present[site, allele])
        y = np.array(y)
        result = {"region": region, "candidates": len(y),
                  "events": int(y.sum())}
        if y.sum() and y.sum() < len(y):
            result["mechanism_auc"] = round(float(
                roc_auc_score(y, np.array(model_score))), 4)
            result["persistence_auc"] = round(float(
                roc_auc_score(y, np.array(persist_score))), 4)
        rows.append(result)
        print(json.dumps(result))
    pd.DataFrame(rows).to_csv(os.path.join(
        ROOT, "results", "tables", "mechanism_cross_region.csv"), index=False)


if __name__ == "__main__":
    main()
