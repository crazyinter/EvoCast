"""Influenza HA1 frequency panel built from accumulated branch mutations."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from .amino import AA_ORDER


def _accumulate_ha1(tree):
    """Walk the tree and return each tip's accumulated HA1 mutation set."""
    tips = []

    def walk(node, inherited):
        ha1 = node.get("branch_attrs", {}).get("mutations", {}).get("HA1", [])
        changes = dict(inherited)
        for m in ha1:
            pos = int(m[1:-1])
            new_aa = m[-1]
            if new_aa in AA_ORDER:
                changes[pos] = new_aa
        if "children" not in node:
            date = node["node_attrs"]["num_date"]["value"]
            tips.append((date, changes))
            return
        for child in node["children"]:
            walk(child, changes)

    walk(tree, {})
    return tips


def build_flu_panel(path, bin_months=3):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    tips = _accumulate_ha1(data["tree"])

    positions = sorted({p for _, changes in tips for p in changes})
    # Reference = modal allele at the earliest time bin (root-like background).
    dates = np.array([d for d, _ in tips])
    bin_edges = np.arange(np.floor(dates.min() * 4) / 4,
                          np.ceil(dates.max() * 4) / 4 + 0.25,
                          bin_months / 12.0)
    bins = np.digitize(dates, bin_edges) - 1

    # Reference allele per position = earliest-bin majority, with a global
    # modal-allele fallback when the position is unobserved in the first bin.
    reference = {}
    earliest_bin = min(b for b in bins if b >= 0)
    global_counts = {pos: {} for pos in positions}
    for _, changes in tips:
        for pos, aa in changes.items():
            global_counts[pos][aa] = global_counts[pos].get(aa, 0) + 1
    for pos in positions:
        counts = {}
        for b, (_, changes) in zip(bins, tips):
            if b == earliest_bin and pos in changes:
                counts[changes[pos]] = counts.get(changes[pos], 0) + 1
        if counts:
            reference[pos] = max(counts, key=counts.get)
        elif global_counts[pos]:
            reference[pos] = max(global_counts[pos],
                                 key=global_counts[pos].get)
        else:
            reference[pos] = None

    valid_bins = sorted(set(b for b in bins if b >= 0))
    n_sites = len(positions)
    panel = torch.zeros(len(valid_bins), n_sites, 20)
    bin_dates = []
    for t, b in enumerate(valid_bins):
        members = [tips[i] for i in range(len(tips)) if bins[i] == b]
        bin_dates.append(float(np.mean([d for d, _ in members])))
        for site_idx, pos in enumerate(positions):
            counts = np.zeros(20)
            for _, changes in members:
                aa = changes.get(pos, reference[pos])
                if aa is not None and aa in AA_ORDER:
                    counts[AA_ORDER.index(aa)] += 1
            if counts.sum():
                panel[t, site_idx] = torch.tensor(counts / counts.sum())
            else:
                ref_aa = reference[pos]
                if ref_aa is not None and ref_aa in AA_ORDER:
                    panel[t, site_idx, AA_ORDER.index(ref_aa)] = 1.0
                else:
                    panel[t, site_idx] = 1.0 / 20.0
    return panel, torch.tensor(bin_dates), positions, reference
