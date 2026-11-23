"""Diagnose fixation events and multi-mutation co-occurrence in the all-time panel."""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.amino import AA_ORDER  # noqa: E402

blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel, dates, totals = blob["panel"].numpy(), blob["dates"], blob["totals"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
p_start = json.load(open(os.path.join(ROOT, "configs",
                                      "config.json")))["position_start"]

# Find all (site, allele) that ever cross 0.5, and their first crossing time.
events = []
for site in range(panel.shape[1]):
    for allele in range(panel.shape[2]):
        if allele == AA_ORDER.index(reference[site]):
            continue
        traj = panel[:, site, allele]
        crosses = np.where(traj >= 0.5)[0]
        rare_before = np.where(traj < 0.15)[0]
        if len(crosses) and len(rare_before):
            first_rare = rare_before[0]
            first_fix = crosses[0]
            if first_fix > first_rare:
                events.append((site, allele, first_rare, first_fix))

print("total fixation events (rare -> fixed):", len(events))
# Group by fixation time to see how many mutations fix together.
from collections import defaultdict
by_fix = defaultdict(list)
for site, allele, r, f in events:
    by_fix[f].append((site, allele))
multi = {f: v for f, v in by_fix.items() if len(v) > 1}
print("time bins with >1 simultaneous fixation:", len(multi))
for f, v in sorted(multi.items())[:12]:
    labels = [f"{reference[s]}{s+p_start}{AA_ORDER[a]}" for s, a in v]
    print(f"  fix_bin {f} (date~{dates[f]:.2f}): {labels}")

# Background-dependence: spread of a mutation's effect across the 5 DMS backgrounds.
import pandas as pd
vs = pd.read_csv(os.path.join(ROOT, "data", "raw", "rbd_variants",
                              "final_variant_scores.csv"))
spread = vs.groupby("mutation")["delta_bind"].std().dropna()
print("delta_bind across-background std: median",
      round(float(spread.median()), 4), "max", round(float(spread.max()), 4))
