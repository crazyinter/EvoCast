"""Inspect bin counts and key mutation trajectories on the all-time tree."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.tree_data import build_frequency_table, extract_tips  # noqa: E402

tree = json.load(open(os.path.join(
    ROOT, "data", "raw", "ncov_open_global_alltime.json"), encoding="utf-8"))["tree"]
tips = extract_tips(tree)
print("tips:", len(tips))

freq, bins = build_frequency_table(tips, min_total=1)
totals = bins["total"].values
print("total bins:", len(totals))
for threshold in (10, 15, 20, 30):
    print(f"bins with >= {threshold} tips:", int((totals >= threshold).sum()))
print("median bin total:", int(np.median(totals)))
print("bin total quantiles:",
      np.percentile(totals, [10, 25, 50, 75, 90]).astype(int))

# Key trajectories (Omicron and post-Omicron mutations).
key = ["N501Y", "E484K", "L452R", "T478K", "K417N",
       "F486P", "L455S", "R346T", "N460K", "V445H", "S490G"]
for label in key:
    pos = int(label[1:-1])
    allele = label[-1]
    sub = freq[(freq.position == pos) & (freq.allele == allele)].sort_values("date")
    if len(sub):
        peak = sub.frequency.max()
        first = sub.date.iloc[0]
        print(f"{label}: first_bin={first:.2f} peak_freq={peak:.2f} n_bins={len(sub)}")
    else:
        print(f"{label}: NOT OBSERVED")
