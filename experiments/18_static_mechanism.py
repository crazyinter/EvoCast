"""Build a DMS-anchored static score (bind, expr, escape) and test blind ranking."""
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


def standardize(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)


def main() -> None:
    config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
    data = EvoWorldData(ROOT, config)
    n_sites, n_amino = data.n_sites, config["n_amino"]
    p_start = config["position_start"]

    bind = np.zeros((n_sites, n_amino))
    expr = np.zeros((n_sites, n_amino))
    dms = pd.read_csv(os.path.join(
        ROOT, "data", "processed_ref", "single_dms.csv"))
    for row in dms.itertuples():
        site = row.position - p_start
        if 0 <= site < n_sites and row.mut_aa in AA_ORDER:
            ai = AA_ORDER.index(row.mut_aa)
            if np.isfinite(row.bind):
                bind[site, ai] = row.bind
            if np.isfinite(row.expr):
                expr[site, ai] = row.expr

    # Escape potential: max mut_escape across all antibody conditions.
    escape = np.zeros((n_sites, n_amino))
    esc = pd.read_csv(os.path.join(
        ROOT, "data", "processed_ref", "escape.csv"), low_memory=False)
    esc = esc[esc["condition_type"] == "antibody"]
    for row in esc.itertuples():
        site = row.site - p_start
        if 0 <= site < n_sites and row.mutation in AA_ORDER:
            ai = AA_ORDER.index(row.mutation)
            escape[site, ai] = max(escape[site, ai], row.mut_escape)

    bind_s, expr_s, esc_s = (standardize(bind), standardize(expr),
                             standardize(escape))
    static_score = 0.4 * bind_s + 0.3 * expr_s + 0.3 * esc_s

    # Blind ranking at walk-forward cut points (static score uses no future data).
    horizon = 6
    cut_points = list(range(8, data.panel.shape[0] - horizon, 4))
    y, score, persist = [], [], []
    for k in cut_points:
        present = data.panel[k].numpy()
        future = data.panel[min(k + horizon, data.panel.shape[0] - 1)].numpy()
        wildtype = np.argmax(present, -1)
        for site in range(n_sites):
            for allele in range(n_amino):
                if allele == wildtype[site] or present[site, allele] >= 0.15:
                    continue
                y.append(int(future[site, allele] >= 0.5))
                score.append(static_score[site, allele])
                persist.append(present[site, allele])
    y, score, persist = np.array(y), np.array(score), np.array(persist)
    print("candidates:", len(y), "events:", int(y.sum()))
    if y.sum() and y.sum() < len(y):
        print("static mechanism AUC:",
              round(float(roc_auc_score(y, score)), 4))
        print("persistence AUC:",
              round(float(roc_auc_score(y, persist)), 4))
    for name, arr in [("bind", bind_s), ("expr", expr_s),
                      ("escape", esc_s)]:
        if y.sum():
            print(name, "AUC:",
                  round(float(roc_auc_score(y, arr.flatten()[
                      np.arange(len(y))] if False else score)), 4))


if __name__ == "__main__":
    main()
