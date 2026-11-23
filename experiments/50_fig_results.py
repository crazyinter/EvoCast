"""Core result figure: global blind AUC with CI and independent regional trees."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
comp = pd.read_csv(os.path.join(ROOT, "results", "tables",
                                "final_blind_comparison.csv"))
regional = pd.read_csv(os.path.join(ROOT, "results", "tables",
                                    "evocast_cross_region.csv"))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6),
                         gridspec_kw={"width_ratios": [1.1, 1.0]})

ax = axes[0]
order = ["evocast", "evescape", "fitness", "persistence"]
labels = ["EvoCast", "EVEscape", "Fitness only", "Persistence"]
sub = comp.set_index("method").loc[order]
colors = ["#2c7fb8", "#41b6c4", "#7fcdbb", "#999999"]
x = np.arange(len(order))
err_lo = sub["auc"] - sub["ci_low"]
err_hi = sub["ci_high"] - sub["auc"]
bars = ax.bar(x, sub["auc"], color=colors, width=0.7,
              yerr=[err_lo, err_hi], capsize=4,
              error_kw={"elinewidth": 1.1, "ecolor": "#333333"})
ax.axhline(0.5, color="black", ls=":", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("Walk-forward blind ROC-AUC")
ax.set_ylim(0.5, 0.95)
ax.set_title("Global panel (2020-2026): fixation-event prediction")
for xi, v in zip(x, sub["auc"]):
    ax.text(xi, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)

ax = axes[1]
regions = regional["region"].tolist()
rlabels = ["N. America", "Europe", "Asia"]
xx = np.arange(len(regions))
width = 0.26
ax.bar(xx - width, regional["evocast_auc"], width,
       label="EvoCast", color="#2c7fb8")
ax.bar(xx, regional["fitness_auc"], width,
       label="Fitness", color="#7fcdbb")
ax.bar(xx + width, regional["persistence_auc"], width,
       label="Persistence", color="#999999")
ax.set_xticks(xx)
ax.set_xticklabels(rlabels, fontsize=9.5)
ax.set_ylabel("Blind ROC-AUC")
ax.set_ylim(0.5, 0.9)
ax.set_title("Independent regional trees")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
for i in range(len(regions)):
    ax.text(i - width, regional["evocast_auc"][i] + 0.01,
            f"{regional['evocast_auc'][i]:.2f}", ha="center", fontsize=7.5)

fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig3_main_results.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
