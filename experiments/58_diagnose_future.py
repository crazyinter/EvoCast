"""Diagnose mutations that rose to high frequency after the 2022 freeze."""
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
panel, dates = blob["panel"].numpy(), blob["dates"]
cut22 = int(np.argmin(np.abs(np.array(dates) - 2022.95)))
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
wt22 = panel[cut22].argmax(-1)
rows = []
for s in range(panel.shape[1]):
    for a in range(panel.shape[2]):
        if a == wt22[s]:
            continue
        future_max = panel[cut22 + 1:, s, a].max()
        if future_max >= 0.3:
            rows.append((331 + s, reference[s], AA_ORDER[a],
                         round(panel[cut22, s, a], 3), round(future_max, 3)))
print("mutations reaching >=0.3 after freeze:", len(rows))
for r in sorted(rows, key=lambda x: -x[4]):
    print(f"{r[1]}{r[0]}{r[2]}  freq@2022={r[3]:.3f}  futureMax={r[4]:.3f}")
