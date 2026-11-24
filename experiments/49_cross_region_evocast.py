"""Cross-region validation of EvoCast on independent regional trees.

Builds monthly RBD panels for three geographic regions from the Nextstrain
open regional trees and runs the same rolling-origin blind evaluation used in
the global analysis. The regional trees are downloaded by
``29_download_alltime.py``.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.evocast import accessibility  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402
from evoworld.tree_data import build_frequency_table, extract_tips  # noqa: E402

REGIONS = ["north-america", "europe", "asia"]


def region_panel(region, reference, p_start):
    """Build a monthly (time x site x amino) panel from a regional tree."""
    path = os.path.join(ROOT, "data", "raw", f"ncov_open_{region}.json")
    with open(path, encoding="utf-8") as fh:
        tree = json.load(fh)["tree"]
    tips = extract_tips(tree)
    freq_df, _ = build_frequency_table(tips, min_total=20)
    dates = sorted(freq_df["date"].unique())
    n_sites = len(reference)
    panel = torch.zeros(len(dates), n_sites, 20)
    wt_index = [AA_ORDER.index(aa) for aa in reference]
    for t in range(len(dates)):
        for i, a in enumerate(wt_index):
            panel[t, i, a] = 1.0
    for row in freq_df.itertuples():
        if row.allele not in AA_ORDER:
            continue
        t = dates.index(row.date)
        panel[t, row.position - p_start, AA_ORDER.index(row.allele)] = row.frequency
    for t in range(len(dates)):
        for site in range(n_sites):
            wt = wt_index[site]
            mutant = panel[t, site].sum() - panel[t, site, wt]
            panel[t, site, wt] = (1 - mutant).clamp_min(0)
        panel[t] /= panel[t].sum(-1, keepdim=True)
    return panel, torch.tensor(dates)


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


def main():
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    p_start = config["position_start"]
    reference = open(os.path.join(ROOT, "data", "processed_ref",
                                  "reference_seq.txt")).read().strip()
    n_sites, n_amino = len(reference), config["n_amino"]
    fit, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)

    rows = []
    for region in REGIONS:
        panel, _ = region_panel(region, reference, p_start)
        panel = panel.numpy()
        store = {"evocast": [], "fitness": [], "persistence": []}
        ys = []
        for cut in range(8, panel.shape[0] - 6, 4):
            present = panel[cut]
            future = panel[min(cut + 6, panel.shape[0] - 1)]
            history = panel[max(0, cut - 12):cut + 1]
            acc = accessibility(history)
            acc_b = np.broadcast_to(acc.reshape(-1, 1), (n_sites, n_amino))
            scores = {"evocast": z(fit) + z(acc_b),
                      "fitness": z(fit),
                      "persistence": present}
            wt = present.argmax(-1)
            for s in range(n_sites):
                for a in range(n_amino):
                    if a == wt[s] or present[s, a] >= 0.15:
                        continue
                    ys.append(int(future[s, a] >= 0.5))
                    for m in store:
                        store[m].append(scores[m][s, a])
        y = np.array(ys)
        result = {"region": region, "events": int(y.sum()),
                  "candidates": len(y)}
        for m in store:
            result[m + "_auc"] = round(roc_auc_score(y, np.array(store[m])), 4)
        rows.append(result)
        print(json.dumps(result))

    print("\nCross-region blind AUC:")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
