"""Evaluate statistical baselines on the same rolling-origin cut points."""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.baselines import (  # noqa: E402
    linear_trend_forecast,
    mean_reversion_forecast,
    persistence_forecast,
)
from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.evaluation import frequency_trajectory_error  # noqa: E402


def event_metrics(pred, panel, start, horizon):
    present = panel[start].numpy()
    future = panel[min(start + horizon, panel.shape[0] - 1)].numpy()
    final = pred[-1].numpy()
    wildtype = np.argmax(present, axis=-1)
    labels, scores = [], []
    for site in range(panel.shape[1]):
        for allele in range(panel.shape[2]):
            if allele == wildtype[site] or present[site, allele] >= 0.15:
                continue
            labels.append(int(future[site, allele] >= 0.5))
            scores.append(final[site, allele])
    labels, scores = np.array(labels), np.array(scores)
    if labels.sum() and labels.sum() < len(labels):
        return (roc_auc_score(labels, scores),
                average_precision_score(labels, scores))
    return None


def main() -> None:
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    data = EvoWorldData(ROOT, config)
    horizon = 6
    n_time = data.panel.shape[0]
    cut_points = list(range(2, n_time - horizon, 3))

    methods = {
        "persistence": persistence_forecast,
        "linear_trend": linear_trend_forecast,
        "mean_reversion": mean_reversion_forecast,
    }
    rows = []
    for name, func in methods.items():
        rmses, pearsons, aucs, aps = [], [], [], []
        for start in cut_points:
            pred = func(data.panel, start, horizon)
            target = data.panel[start + 1:start + 1 + horizon]
            err = frequency_trajectory_error(pred, target)
            rmses.append(err["rmse"])
            pearsons.append(err["pearson"])
            ev = event_metrics(pred, data.panel, start, horizon)
            if ev:
                aucs.append(ev[0])
                aps.append(ev[1])
        rows.append({
            "method": name,
            "rmse": round(float(np.mean(rmses)), 4),
            "pearson": round(float(np.mean(pearsons)), 4),
            "auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "ap": round(float(np.mean(aps)), 4) if aps else None,
        })
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
