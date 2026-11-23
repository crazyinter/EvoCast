"""Leave-one-serum inversion with the differentiable mixture layer."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.intervention import antibody_profile  # noqa: E402
from evoworld.mixing import DifferentiableMixture  # noqa: E402


def main() -> None:
    n_sites, n_amino, p_start = 201, 20, 331
    escape_df = pd.read_csv(os.path.join(
        ROOT, "data", "raw", "rbd_variants", "escape_data.csv"),
        low_memory=False)
    antibodies = escape_df[escape_df["condition_type"] == "antibody"
                           ]["condition"].unique()
    sera = escape_df[escape_df["condition_type"] == "serum"
                     ]["condition"].unique()
    rng = np.random.default_rng(0)
    ab_sample = rng.choice(antibodies, size=120, replace=False)

    library = torch.tensor(np.stack([
        antibody_profile(escape_df, c, p_start, n_sites, n_amino)
        .numpy().flatten() for c in ab_sample]), dtype=torch.float32)

    correlations, active_counts = [], []
    for serum in sera:
        target = torch.tensor(antibody_profile(
            escape_df, serum, p_start, n_sites, n_amino)
            .numpy().flatten(), dtype=torch.float32)
        mixture = DifferentiableMixture(library)
        optimizer = torch.optim.Adam([mixture.logits], lr=0.05)
        for _ in range(300):
            optimizer.zero_grad()
            loss = ((mixture.effective_profile() - target) ** 2).mean()
            loss.backward()
            optimizer.step()
        pred = mixture.effective_profile().detach().numpy()
        correlations.append(spearmanr(pred, target.numpy()).statistic)
        active_counts.append(int((mixture.weights() > 1e-4).sum()))

    print("serum count:", len(sera))
    print("differentiable inversion Spearman: mean",
          round(float(np.nanmean(correlations)), 4), "median",
          round(float(np.nanmedian(correlations)), 4))
    print("mean active antibody components:",
          round(float(np.mean(active_counts)), 1))
    pd.DataFrame({"serum": sera, "spearman": correlations,
                  "active": active_counts}).to_csv(
        os.path.join(ROOT, "results", "tables", "serum_inversion.csv"),
        index=False)


if __name__ == "__main__":
    main()
