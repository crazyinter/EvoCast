"""Construct DMS-anchored mechanism fitness tensors aligned to the panel."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .amino import AA_ORDER


def _standardize(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)


def build_effect_arrays(root, n_sites, n_amino, position_start):
    bind = np.zeros((n_sites, n_amino))
    expr = np.zeros((n_sites, n_amino))
    dms = pd.read_csv(os.path.join(
        root, "data", "processed_ref", "single_dms.csv"))
    for row in dms.itertuples():
        site = row.position - position_start
        if 0 <= site < n_sites and row.mut_aa in AA_ORDER:
            ai = AA_ORDER.index(row.mut_aa)
            if np.isfinite(row.bind):
                bind[site, ai] = row.bind
            if np.isfinite(row.expr):
                expr[site, ai] = row.expr

    escape = np.zeros((n_sites, n_amino))
    esc = pd.read_csv(os.path.join(
        root, "data", "processed_ref", "escape.csv"), low_memory=False)
    esc = esc[esc["condition_type"] == "antibody"]
    for row in esc.itertuples():
        site = row.site - position_start
        if 0 <= site < n_sites and row.mutation in AA_ORDER:
            ai = AA_ORDER.index(row.mutation)
            escape[site, ai] = max(escape[site, ai], row.mut_escape)

    return bind, expr, escape


def mechanism_fitness(root, n_sites, n_amino, position_start,
                      weights=(0.4, 0.3, 0.3)):
    bind, expr, escape = build_effect_arrays(
        root, n_sites, n_amino, position_start)
    bind_s = _standardize(bind)
    expr_s = _standardize(expr)
    esc_s = _standardize(escape)
    score = (weights[0] * bind_s + weights[1] * expr_s
             + weights[2] * esc_s)
    return score, (bind_s, expr_s, esc_s)
