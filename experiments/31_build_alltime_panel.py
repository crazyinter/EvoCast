"""Build and save the unified all-time RBD panel (2020-2026)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.tree_data import build_frequency_table, extract_tips  # noqa: E402


def main() -> None:
    tree = json.load(open(os.path.join(
        ROOT, "data", "raw", "ncov_open_global_alltime.json"),
        encoding="utf-8"))["tree"]
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    p_start = config["position_start"]
    reference = open(os.path.join(ROOT, "data", "processed_ref",
                                  "reference_seq.txt")).read().strip()
    n_sites = len(reference)

    tips = extract_tips(tree)
    freq_df, bin_df = build_frequency_table(tips, min_total=1)
    dates = sorted(freq_df["date"].unique())
    all_dates = list(bin_df["date"].values)
    totals = dict(zip(bin_df["date"], bin_df["total"]))

    panel = torch.zeros(len(all_dates), n_sites, 20)
    wt_index = [AA_ORDER.index(aa) for aa in reference]
    for t in range(len(all_dates)):
        for i, ai in enumerate(wt_index):
            panel[t, i, ai] = 1.0

    for row in freq_df.itertuples():
        if row.allele not in AA_ORDER:
            continue
        t = all_dates.index(row.date)
        panel[t, row.position - p_start, AA_ORDER.index(row.allele)] = row.frequency

    for t in range(len(all_dates)):
        for site in range(n_sites):
            wt = wt_index[site]
            mutant = panel[t, site].sum() - panel[t, site, wt]
            panel[t, site, wt] = (1 - mutant).clamp_min(0)
        panel[t] /= panel[t].sum(-1, keepdim=True)

    total_arr = np.array([totals[d] for d in all_dates])
    out = os.path.join(ROOT, "data", "processed")
    torch.save({"panel": panel, "dates": np.array(all_dates),
                "totals": total_arr},
               os.path.join(out, "alltime_panel.pt"))
    freq_df.to_csv(os.path.join(out, "alltime_frequencies.csv"), index=False)
    print("saved panel:", tuple(panel.shape))
    print("bins >=15:", int((total_arr >= 15).sum()), "/", len(all_dates))
    print("date range:", round(min(all_dates), 2), round(max(all_dates), 2))


if __name__ == "__main__":
    main()
