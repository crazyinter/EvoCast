"""Counterfactual intervention: antibody-conditioned fitness and validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .amino import AA_ORDER
from .dynamics import build_mutation_matrix, mutation_step, selection_step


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


def intervention_rollout(model, environment, data, config, device,
                         initial_freq: torch.Tensor,
                         escape_profile: torch.Tensor, strength: float,
                         horizon: int, dates_norm: torch.Tensor) -> torch.Tensor:
    """Roll out under an antibody that adds escape to the intrinsic fitness."""
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], config["n_amino"], device)
    current = initial_freq
    states = []
    for h in range(horizon):
        date = dates_norm[h] if h < len(dates_norm) else dates_norm[-1]
        env = environment(date)
        intrinsic_fitness = model(
            data.seq_onehot.to(device), env, data.contact.to(device))
        total_fitness = intrinsic_fitness + strength * escape_profile.to(device)
        current = mutation_step(
            selection_step(current, total_fitness,
                           config["model"]["temperature"]), q)
        states.append(current)
    return torch.stack(states, dim=0)


def select_conditions(escape_df: pd.DataFrame, n_holdout: int = 20,
                      seed: int = 42) -> list[str]:
    """Choose well-populated antibody conditions for held-out validation."""
    counts = escape_df.groupby("condition").size()
    eligible = counts[counts >= 150].index.tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(eligible)
    return eligible[:n_holdout]
