"""Main result figure: blind AUC across methods and independent regions."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Global walk-forward blind AUC (point estimates from the saved experiments).
global_methods = {
    "Mechanism\nrollout": 0.7863,
    "Mechanism\nstatic": 0.8094,
    "Time-MLP\n(history only)": 0.5281,
    "Linear\ntrend": 0.5925,
    "Persistence": 0.6239,
}
regional = pd.read_csv(os.path.join(
    ROOT, "results", "tables", "mechanism_cross_region.csv"))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6),
                         gridspec_kw={"width_ratios": [1.15, 1.0]})

ax = axes[0]
names = list(global_methods)
vals = [global_methods[n] for n in names]
colors = ["#2c7fb8", "#7fcdbb", "#d95f0e", "#999999", "#636363"]
bars = ax.bar(np.arange(len(names)), vals, color=colors, width=0.72)
ax.axhline(0.5, color="black", ls=":", lw=1)
ax.set_xticks(np.arange(len(names)))
ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel("Walk-forward blind ROC-AUC")
ax.set_ylim(0.45, 0.9)
ax.set_title("Global panel: fixation-event prediction")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
            ha="center", fontsize=8.5)

ax = axes[1]
regions = regional["region"].tolist()
x = np.arange(len(regions))
width = 0.36
ax.bar(x - width / 2, regional["mechanism_auc"], width,
       label="Mechanism (no frequency training)", color="#2c7fb8")
ax.bar(x + width / 2, regional["persistence_auc"], width,
       label="Persistence", color="#999999")
ax.set_xticks(x)
ax.set_xticklabels([r.replace("-", "\n") for r in regions], fontsize=9)
ax.set_ylabel("Blind ROC-AUC")
ax.set_ylim(0.45, 0.95)
ax.set_title("Independent regional trees")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
for i, (m, p) in enumerate(zip(regional["mechanism_auc"],
                                regional["persistence_auc"])):
    ax.text(i - width / 2, m + 0.008, f"{m:.2f}", ha="center", fontsize=8)
    ax.text(i + width / 2, p + 0.008, f"{p:.2f}", ha="center", fontsize=8)

fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig3_main_results.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
