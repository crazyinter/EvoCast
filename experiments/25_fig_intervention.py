"""Intervention optimization: gradient-designed cocktail vs baselines."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Aggregate the known risk values (from experiment 08).
methods = ["Gradient\n(EvoWorld)", "Random\nbest of 50", "Random\nmean",
           "Equal\nweight"]
risks = [0.0007, 0.0115, 0.1506, 0.129]
colors = ["#2c7fb8", "#7fcdbb", "#bcbddc", "#999999"]

fig, ax = plt.subplots(figsize=(8, 4.8))
bars = ax.bar(np.arange(len(methods)), risks, color=colors, width=0.7)
ax.set_xticks(np.arange(len(methods)))
ax.set_xticklabels(methods)
ax.set_ylabel("Hotspot escape risk after 6-month rollout")
ax.set_title("Differentiable antibody-cocktail design (9 antibodies)")
for b, v in zip(bars, risks):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}",
            ha="center", fontsize=9)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig6_intervention.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
