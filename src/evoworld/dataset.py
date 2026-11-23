"""Assemble tensors for training: reference one-hot, contact, frequency panels."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from .amino import AA_ORDER


def load_reference(path: str) -> str:
    """Read the RBD reference sequence."""
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


def sequence_onehot(sequence: str) -> torch.Tensor:
    """One-hot encode a reference sequence: (n_sites, n_amino)."""
    index = [AA_ORDER.index(aa) for aa in sequence]
    return torch.nn.functional.one_hot(
        torch.tensor(index), num_classes=len(AA_ORDER)
    ).float()


def build_frequency_panel(
    freq_csv: str,
    count_csv: str,
    reference: str,
    position_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build full (T, n_sites, n_amino) frequency tensors and per-bin totals."""
    freq_df = pd.read_csv(freq_csv)
    count_df = pd.read_csv(count_csv)
    n_sites = len(reference)
    n_amino = len(AA_ORDER)

    dates = sorted(freq_df["date"].unique())
    panel = torch.zeros(len(dates), n_sites, n_amino)
    totals = torch.zeros(len(dates))

    # Start each site at its wild-type allele; mutant frequencies fill in below.
    wt_index = [AA_ORDER.index(aa) for aa in reference]
    for t, _ in enumerate(dates):
        for i, aa_idx in enumerate(wt_index):
            panel[t, i, aa_idx] = 1.0

    date_to_t = {d: t for t, d in enumerate(dates)}
    for row in freq_df.itertuples():
        if row.allele not in AA_ORDER:
            continue
        t = date_to_t[row.date]
        site = row.position - position_start
        allele = AA_ORDER.index(row.allele)
        panel[t, site, allele] = row.frequency

    # Recompute wild-type mass as the residual so each site sums to one.
    for t, _ in enumerate(dates):
        for site in range(n_sites):
            wt = wt_index[site]
            mutant_mass = panel[t, site].sum() - panel[t, site, wt]
            panel[t, site, wt] = (1.0 - mutant_mass).clamp_min(0.0)
        panel[t] = panel[t] / panel[t].sum(dim=-1, keepdim=True)

    for t, d in enumerate(dates):
        totals[t] = float(count_df.loc[count_df["date"] == d, "total"].iloc[0])

    return panel, totals, torch.tensor(dates)


class EvoWorldData:
    """Container holding all tensors needed to train and evaluate the model."""

    def __init__(self, root: str, config: dict) -> None:
        p_start = config["position_start"]
        processed = os.path.join(root, "data", "processed")
        ref_path = os.path.join(root, "data", "processed_ref", "reference_seq.txt")
        self.reference = load_reference(ref_path)
        self.seq_onehot = sequence_onehot(self.reference)
        contact = np.load(os.path.join(
            root, "data", "processed_ref", "graph.npz"))["contact"]
        self.contact = torch.tensor(contact, dtype=torch.float32)
        self.panel, self.totals, self.dates = build_frequency_panel(
            os.path.join(processed, "rbd_frequencies.csv"),
            os.path.join(processed, "monthly_counts.csv"),
            self.reference, p_start)
        self.n_sites = len(self.reference)
