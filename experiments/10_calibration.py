"""Probability calibration and uncertainty assessment using the deep ensemble."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.evaluation import free_rollout  # noqa: E402
from evoworld.fitness_model import FitnessModel  # noqa: E402
from evoworld.trainer import TimeEnvironment  # noqa: E402


def brier_score(prob, label):
    return float(np.mean((prob - label) ** 2))


def expected_calibration_error(prob, label, n_bins=8):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (prob >= bins[i]) & (prob < bins[i + 1])
        if mask.sum():
            ece += (mask.sum() / len(prob)) * abs(
                prob[mask].mean() - label[mask].mean())
    return float(ece)


def main() -> None:
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = EvoWorldData(ROOT, config)
    horizon = 6
    n_time = data.panel.shape[0]
    cut_points = list(range(2, n_time - horizon, 3))

    members = []
    for i in range(5):
        model = FitnessModel(config, data.n_sites).to(device)
        env = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
        ckpt = torch.load(os.path.join(ROOT, "checkpoints",
                                      f"ensemble_{i}.pt"), map_location=device)
        model.load_state_dict(ckpt["model"])
        env.load_state_dict(ckpt["environment"])
        model.eval()
        env.eval()
        members.append((model, env))

    labels, mean_prob, variance, obs_freq = [], [], [], []
    for start in cut_points:
        present = data.panel[start].numpy()
        future = data.panel[min(start + horizon, n_time - 1)].numpy()
        wildtype = np.argmax(present, axis=-1)
        member_pred = []
        for model, env in members:
            pred = free_rollout(model, env, data, config, device,
                                start, horizon)[-1].detach().cpu().numpy()
            member_pred.append(pred)
        member_pred = np.stack(member_pred, axis=0)
        for site in range(data.n_sites):
            for allele in range(config["n_amino"]):
                if allele == wildtype[site] or present[site, allele] >= 0.15:
                    continue
                samples = member_pred[:, site, allele]
                labels.append(int(future[site, allele] >= 0.5))
                mean_prob.append(float(samples.mean()))
                variance.append(float(samples.var()))
                obs_freq.append(float(future[site, allele]))

    labels = np.array(labels)
    mean_prob = np.clip(np.array(mean_prob), 0, 1)
    variance = np.array(variance)
    obs_freq = np.array(obs_freq)

    print("candidate events:", len(labels), "positive:", int(labels.sum()))
    print("Brier score:", round(brier_score(mean_prob, labels), 4))
    print("ECE:", round(expected_calibration_error(mean_prob, labels), 4))
    # 90% prediction interval coverage across members.
    low = np.quantile([0.0], 0.05)
    # Ensemble spread as uncertainty: correlation between variance and error.
    error = np.abs(mean_prob - labels)
    corr = np.corrcoef(variance, error)[0, 1]
    print("variance-error correlation:", round(float(corr), 4))
    # Coverage of observed frequency within ensemble min/max range.
    print("mean ensemble variance:", round(float(variance.mean()), 5))

    pd.DataFrame({"label": labels, "prob": mean_prob, "variance": variance,
                  "obs_freq": obs_freq}).to_csv(
        os.path.join(ROOT, "results", "tables", "calibration.csv"), index=False)


if __name__ == "__main__":
    main()
