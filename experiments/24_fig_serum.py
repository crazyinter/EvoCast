"""Serum inversion: differentiable mixture vs linear / sparse baselines."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
inv = pd.read_csv(os.path.join(ROOT, "results", "tables",
                               "serum_inversion.csv"))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

ax = axes[0]
ax.hist(inv["spearman"], bins=18, color="#2c7fb8", alpha=0.85,
        edgecolor="white")
ax.axvline(0.7002, color="#636363", ls="--", lw=1.6,
           label="Linear mixture (0.70)")
ax.axvline(0.7802, color="#d95f0e", ls="--", lw=1.6,
           label="Lasso (0.78)")
ax.axvline(inv["spearman"].mean(), color="#d62728", lw=2,
           label=f"EvoWorld differentiable ({inv['spearman'].mean():.2f})")
ax.set_xlabel("Serum-profile reconstruction Spearman")
ax.set_ylabel("Number of sera")
ax.set_title("Leave-one-serum inversion (n=64)")
ax.legend(frameon=False, fontsize=8.5)

ax = axes[1]
ax.hist(inv["active"], bins=15, color="#7fcdbb", edgecolor="white")
ax.axvline(inv["active"].mean(), color="black", ls="--",
           label=f"Mean {inv['active'].mean():.1f} components")
ax.set_xlabel("Active antibody components")
ax.set_ylabel("Number of sera")
ax.set_title("Sparsity of the recovered mixture")
ax.legend(frameon=False)

fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig5_serum.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
