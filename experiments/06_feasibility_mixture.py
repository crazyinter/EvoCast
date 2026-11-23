"""Feasibility: can monoclonal-antibody fingerprints reconstruct serum profiles?"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Lasso, LinearRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.intervention import antibody_profile  # noqa: E402


def main() -> None:
    config_n_sites = 201
    n_amino = 20
    p_start = 331
    escape_df = pd.read_csv(os.path.join(
        ROOT, "data", "raw", "rbd_variants", "escape_data.csv"),
        low_memory=False)

    antibodies = (escape_df[escape_df["condition_type"] == "antibody"]
                  ["condition"].unique())
    sera = escape_df[escape_df["condition_type"] == "serum"]["condition"].unique()

    # Use a tractable, diverse subset of antibodies as the mixing dictionary.
    rng = np.random.default_rng(0)
    ab_sample = rng.choice(antibodies, size=120, replace=False)
    ab_matrix = np.stack([
        antibody_profile(escape_df, c, p_start, config_n_sites,
                         n_amino).numpy().flatten()
        for c in ab_sample], axis=0).T  # (features, n_antibodies)

    lin_corrs, lasso_corrs = [], []
    for serum in sera:
        target = antibody_profile(escape_df, serum, p_start, config_n_sites,
                                  n_amino).numpy().flatten()
        lin = LinearRegression().fit(ab_matrix, target)
        pred_lin = lin.predict(ab_matrix)
        lasso = Lasso(alpha=0.02, max_iter=3000).fit(ab_matrix, target)
        pred_lasso = lasso.predict(ab_matrix)
        lin_corrs.append(spearmanr(pred_lin, target).statistic)
        lasso_corrs.append(spearmanr(pred_lasso, target).statistic)

    print("serum count:", len(sera))
    print("linear-mixture Spearman: mean",
          round(float(np.nanmean(lin_corrs)), 4), "median",
          round(float(np.nanmedian(lin_corrs)), 4))
    print("sparse-mixture Spearman: mean",
          round(float(np.nanmean(lasso_corrs)), 4), "median",
          round(float(np.nanmedian(lasso_corrs)), 4))


if __name__ == "__main__":
    main()
