"""Evaluate a trained checkpoint across rolling-origin cut points."""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.evaluation import (  # noqa: E402
    define_fixation_events,
    free_rollout,
    frequency_trajectory_error,
    predicted_event_scores,
)
from evoworld.fitness_model import FitnessModel  # noqa: E402
from evoworld.trainer import TimeEnvironment  # noqa: E402


def load_checkpoint(tag, config, data, device):
    model = FitnessModel(config, data.n_sites).to(device)
    environment = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
    ckpt = torch.load(os.path.join(ROOT, "checkpoints",
                                   f"evoworld_{tag}.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    environment.load_state_dict(ckpt["environment"])
    model.eval()
    environment.eval()
    return model, environment


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "debug"
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = EvoWorldData(ROOT, config)
    model, environment = load_checkpoint(tag, config, data, device)

    horizon = 6
    n_time = data.panel.shape[0]
    cut_points = list(range(2, n_time - horizon, 3))
    errors, aucs, aps, percentiles, event_counts = [], [], [], [], 0
    all_pred, all_obs = [], []
    for start in cut_points:
        pred = free_rollout(model, environment, data, config, device,
                            start, horizon)
        target = data.panel[start + 1:start + 1 + horizon]
        errors.append(frequency_trajectory_error(pred, target))

        events, _ = define_fixation_events(data.panel, start, horizon)
        pred_scores, obs_freq = predicted_event_scores(pred, data.panel, start)
        # Align event labels with candidate scores.
        candidates = len(pred_scores)
        labels = (obs_freq >= 0.5).astype(int)
        if labels.sum() > 0 and labels.sum() < candidates:
            aucs.append(roc_auc_score(labels, pred_scores))
            aps.append(average_precision_score(labels, pred_scores))
        event_counts += int(labels.sum())
        all_pred.append(pred_scores)
        all_obs.append(obs_freq)
        if labels.sum():
            rank = spearmanr(pred_scores, obs_freq).statistic
            if np.isfinite(rank):
                percentiles.append(rank)

    print("cut points:", len(cut_points), "total fixation events:", event_counts)
    print("frequency RMSE:", round(float(np.mean([e["rmse"] for e in errors])), 4))
    print("frequency Pearson:", round(float(np.mean([e["pearson"] for e in errors])), 4))
    if aucs:
        print("fixation ROC-AUC:", round(float(np.mean(aucs)), 4))
        print("fixation AP:", round(float(np.mean(aps)), 4))
    print("score-observed Spearman:",
          round(float(np.mean(percentiles)), 4) if percentiles else "n/a")


if __name__ == "__main__":
    main()
