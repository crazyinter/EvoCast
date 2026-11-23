"""Test whether DMS scores distinguish mutations that later fix in the panel."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.dataset import EvoWorldData  # noqa: E402


def main() -> None:
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    data = EvoWorldData(ROOT, config)
    p_start = config["position_start"]

    # Maximum frequency reached by each site-allele in the longitudinal panel.
    max_freq = data.panel.max(0).values  # (n_sites, 20)
    dms = pd.read_csv(os.path.join(
        ROOT, "data", "processed_ref", "single_dms.csv"))

    labels, bind, expr, combined = [], [], [], []
    for row in dms.itertuples():
        site = row.position - p_start
        if site < 0 or site >= data.n_sites or row.mut_aa not in AA_ORDER:
            continue
        ai = AA_ORDER.index(row.mut_aa)
        if not np.isfinite(row.bind) or not np.isfinite(row.expr):
            continue
        labels.append(int(max_freq[site, ai] >= 0.5))
        bind.append(row.bind)
        expr.append(row.expr)
        combined.append(0.5 * row.bind + 0.5 * row.expr)

    labels = np.array(labels)
    print("DMS-covered mutations:", len(labels), "that fix:", int(labels.sum()))
    for name, score in [("bind", bind), ("expr", expr),
                        ("bind+expr", combined)]:
        if labels.sum() and labels.sum() < len(labels):
            print(name, "AUC for eventual fixation:",
                  round(float(roc_auc_score(labels, score)), 4))


if __name__ == "__main__":
    main()
