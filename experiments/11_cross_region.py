"""Cross-region independent validation of the globally trained ensemble."""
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
from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.fitness_model import FitnessModel  # noqa: E402
from evoworld.trainer import TimeEnvironment  # noqa: E402
from evoworld.tree_data import build_frequency_table, extract_tips  # noqa: E402


def region_panel(region, reference, p_start):
    with open(os.path.join(ROOT, "data", "raw",
                           f"ncov_open_{region}.json"), encoding="utf-8") as fh:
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


def main() -> None:
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = open(os.path.join(ROOT, "data", "processed_ref",
                                  "reference_seq.txt")).read().strip()
    p_start = config["position_start"]
    seq_onehot = torch.zeros(0)
    from evoworld.dataset import sequence_onehot
    seq_onehot = sequence_onehot(reference).to(device)
    contact = torch.tensor(np.load(os.path.join(
        ROOT, "data", "processed_ref", "graph.npz"))["contact"]).to(device)

    gd = pd.read_csv(os.path.join(ROOT, "data", "processed",
                                  "monthly_counts.csv"))["date"].values
    g_mean, g_std = float(np.mean(gd)), float(np.std(gd))

    members = []
    for i in range(5):
        m = FitnessModel(config, len(reference)).to(device)
        e = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
        ckpt = torch.load(os.path.join(ROOT, "checkpoints",
                                      f"ensemble_{i}.pt"), map_location=device)
        m.load_state_dict(ckpt["model"])
        e.load_state_dict(ckpt["environment"])
        m.eval()
        e.eval()
        members.append((m, e))
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], config["n_amino"], device)

    records = []
    for region in ["north-america", "europe", "asia"]:
        panel, dates = region_panel(region, reference, p_start)
        horizon = 4
        labels, scores, null = [], [], []
        for start in range(2, panel.shape[0] - horizon, 2):
            present = panel[start].numpy()
            future = panel[min(start + horizon, panel.shape[0] - 1)].numpy()
            wildtype = np.argmax(present, -1)
            member_final = []
            for m, e in members:
                cur = panel[start].to(device)
                for h in range(horizon):
                    d = dates[min(start + 1 + h, len(dates) - 1)]
                    d_norm = torch.tensor(
                        (float(d) - g_mean) / g_std, device=device)
                    f = m(seq_onehot, e(d_norm), contact)
                    cur = mutation_step(
                        selection_step(cur, f, config["model"]["temperature"]), q)
                member_final.append(cur.detach().cpu().numpy())
            member_final = np.stack(member_final, 0).mean(0)
            for site in range(panel.shape[1]):
                for allele in range(20):
                    if allele == wildtype[site] or present[site, allele] >= 0.15:
                        continue
                    labels.append(int(future[site, allele] >= 0.5))
                    scores.append(member_final[site, allele])
                    null.append(present[site, allele])
        labels, scores, null = np.array(labels), np.array(scores), np.array(null)
        result = {"region": region, "n_candidates": len(labels),
                  "events": int(labels.sum())}
        if labels.sum() and labels.sum() < len(labels):
            result["model_auc"] = round(float(roc_auc_score(labels, scores)), 4)
            result["persistence_auc"] = round(float(roc_auc_score(labels, null)), 4)
        records.append(result)
        print(json.dumps(result))

    pd.DataFrame(records).to_csv(os.path.join(
        ROOT, "results", "tables", "cross_region.csv"), index=False)


if __name__ == "__main__":
    main()
