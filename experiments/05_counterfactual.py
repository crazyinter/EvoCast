"""Validate counterfactual intervention on held-out antibody conditions."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.fitness_model import FitnessModel  # noqa: E402
from evoworld.intervention import (  # noqa: E402
    antibody_profile,
    intervention_rollout,
    select_conditions,
)
from evoworld.trainer import TimeEnvironment  # noqa: E402


def main() -> None:
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = EvoWorldData(ROOT, config)

    model = FitnessModel(config, data.n_sites).to(device)
    environment = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
    ckpt = torch.load(os.path.join(ROOT, "checkpoints", "evoworld_full.pt"),
                      map_location=device)
    model.load_state_dict(ckpt["model"])
    environment.load_state_dict(ckpt["environment"])
    model.eval()
    environment.eval()

    escape_df = pd.read_csv(os.path.join(
        ROOT, "data", "raw", "rbd_variants", "escape_data.csv"),
        low_memory=False)
    conditions = select_conditions(escape_df, n_holdout=20)

    dates_norm = ((data.dates - data.dates.mean()) / data.dates.std()).to(device)
    horizon = 6
    strength = 2.0
    initial = data.panel[0].to(device)

    correlations, aucs, null_correlations = [], [], []
    for condition in conditions:
        profile = antibody_profile(
            escape_df, condition, config["position_start"],
            data.n_sites, config["n_amino"])
        pred = intervention_rollout(
            model, environment, data, config, device, initial,
            profile, strength, horizon, dates_norm)
        null = intervention_rollout(
            model, environment, data, config, device, initial,
            profile, 0.0, horizon, dates_norm)

        predicted_change = (pred[-1] - initial).detach().cpu().numpy().flatten()
        null_change = (null[-1] - initial).detach().cpu().numpy().flatten()
        truth = profile.numpy().flatten()

        rank = spearmanr(predicted_change, truth).statistic
        if np.isfinite(rank):
            correlations.append(rank)
        null_rank = spearmanr(null_change, truth).statistic
        if np.isfinite(null_rank):
            null_correlations.append(null_rank)

        labels = (truth > np.quantile(truth[truth > 0], 0.8)
                  ).astype(int) if (truth > 0).sum() > 5 else None
        if labels is not None and labels.sum() and labels.sum() < len(labels):
            aucs.append(roc_auc_score(labels, predicted_change))

    print("held-out antibodies:", len(conditions))
    print("intervention Spearman (mean):",
          round(float(np.mean(correlations)), 4))
    print("no-intervention Spearman (mean):",
          round(float(np.mean(null_correlations)), 4))
    print("high-escape AUC (mean):",
          round(float(np.mean(aucs)), 4) if aucs else "n/a")

    out = pd.DataFrame({
        "intervention_spearman": correlations,
        "null_spearman": null_correlations})
    out.to_csv(os.path.join(ROOT, "results", "tables",
                            "counterfactual_validation.csv"), index=False)


if __name__ == "__main__":
    main()
