"""Extract per-month spike mutation frequencies from the open Nextstrain tree.

The tree is traversed once. Each node inherits the parental genotype (a mapping
from spike position to its current amino acid), applies its own branch
mutations, and leaf genotypes are binned in time to build frequency trajectories.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

_MUT_RE = re.compile(r"^([A-Z*\-]+)(\d+)([A-Z*\-]+)$")


@dataclass
class Tip:
    """A sampled sequence with a decimal date and spike genotype."""

    date: float
    genotype: dict[int, str]


def parse_spike_mutation(label: str) -> tuple[int, str, str] | None:
    """Parse 'T478K' into (position, wt, mutant). Return None if unsupported."""
    match = _MUT_RE.match(label.strip())
    if match is None:
        return None
    wt, pos, mut = match.groups()
    # Deletions / complex indels are encoded with '-' and are not point substitutions.
    if "-" in wt or "-" in mut or "*" in wt or "*" in mut:
        return None
    return int(pos), wt, mut


def _apply_branch(genotype: dict[int, str], mutations: list[str]) -> dict[int, str]:
    """Return a copied genotype with the branch's spike mutations applied."""
    new_genotype = dict(genotype)
    for label in mutations:
        parsed = parse_spike_mutation(label)
        if parsed is None:
            continue
        pos, _wt, mut = parsed
        new_genotype[pos] = mut
    return new_genotype


def extract_tips(tree: dict) -> list[Tip]:
    """Walk the tree and collect dated leaves with their spike genotypes."""
    tips: list[Tip] = []
    # Stack entries: (node, inherited genotype)
    stack: list[tuple[dict, dict[int, str]]] = [(tree, {})]
    while stack:
        node, genotype = stack.pop()
        branch_muts = (
            node.get("branch_attrs", {}).get("mutations", {}).get("S", [])
        )
        current = _apply_branch(genotype, branch_muts) if branch_muts else genotype
        children = node.get("children", [])
        if not children:
            date = node.get("node_attrs", {}).get("num_date", {}).get("value")
            if date is not None:
                tips.append(Tip(date=float(date), genotype=current))
        else:
            for child in children:
                stack.append((child, current))
    return tips


def build_frequency_table(
    tips: list[Tip],
    bin_width: float = 1.0 / 12.0,
    min_total: int = 20,
    position_start: int = 331,
    position_end: int = 531,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bin tips in time and compute site-allele frequencies.

    Returns
    -------
    freq_df : long table with columns date, position, allele, count, total, frequency
    bin_df  : per-bin sample counts and date centres
    """
    if not tips:
        raise ValueError("No tips extracted from the tree")
    dates = np.array([t.date for t in tips])
    first = np.floor(dates.min() / bin_width) * bin_width
    bin_index = np.floor((dates - first) / bin_width).astype(int)
    n_bins = int(bin_index.max()) + 1

    bin_centres = first + (np.arange(n_bins) + 0.5) * bin_width
    totals = np.bincount(bin_index, minlength=n_bins)

    # Collect every observed (position, allele) within the requested RBD window.
    records: list[tuple[float, int, str, int]] = []
    for b in range(n_bins):
        if totals[b] < min_total:
            continue
        members = [tips[i] for i in np.where(bin_index == b)[0]]
        counts: dict[tuple[int, str], int] = {}
        for tip in members:
            for pos, allele in tip.genotype.items():
                if position_start <= pos <= position_end:
                    key = (pos, allele)
                    counts[key] = counts.get(key, 0) + 1
        for (pos, allele), count in counts.items():
            records.append((bin_centres[b], pos, allele, count))

    bin_df = pd.DataFrame(
        {"date": bin_centres, "total": totals}
    )
    freq_df = pd.DataFrame(records, columns=["date", "position", "allele", "count"])
    freq_df = freq_df.merge(bin_df, on="date", how="left")
    freq_df["frequency"] = freq_df["count"] / freq_df["total"]
    return freq_df, bin_df
