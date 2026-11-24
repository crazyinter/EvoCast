"""Antibody-conditioned escape profiles used in the design backtest."""
from __future__ import annotations

import pandas as pd
import torch

from .amino import AA_ORDER


def antibody_profile(escape_df: pd.DataFrame, condition: str,
                     position_start: int, n_sites: int,
                     n_amino: int) -> torch.Tensor:
    """Build a (n_sites, n_amino) escape profile for one antibody condition."""
    sub = escape_df[escape_df["condition"] == condition]
    profile = torch.zeros(n_sites, n_amino)
    for row in sub.itertuples():
        if row.mutation not in AA_ORDER:
            continue
        site = row.site - position_start
        if 0 <= site < n_sites:
            allele = AA_ORDER.index(row.mutation)
            profile[site, allele] = float(row.mut_escape)
    # Standardise so intervention strength is comparable across antibodies.
    std = profile.std()
    if std > 1e-9:
        profile = profile / std
    return profile
