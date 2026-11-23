"""Figure 1: EvoCast framework (mechanism-accessibility factorisation)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fig, ax = plt.subplots(figsize=(11.5, 6.4))
ax.set_xlim(0, 11.5)
ax.set_ylim(0, 7)
ax.axis("off")


def box(x, y, w, h, text, color, fontsize=10):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.08,rounding_size=0.12",
                           facecolor=color, edgecolor="#333333", lw=1.2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=14,
                                 lw=1.4, color="#333333"))


# Two orthogonal information streams.
box(0.3, 4.7, 3.0, 1.5,
    "Allele-level mechanism\n\nDMS: binding / expression\nantibody escape",
    "#c6dbef")
box(0.3, 2.4, 3.0, 1.5,
    "Site-level accessibility\n\nhistorical non-WT mass\nBeta-shrinkage estimate",
    "#c6dbef")
box(0.3, 0.6, 3.0, 1.0, "Current population + date cut\n(no future information)",
    "#deebf7")

# Factorisation.
box(4.2, 3.4, 3.0, 1.9,
    "Orthogonal factorisation\n\nstandardise each stream\nz(mechanism) + z(access)",
    "#9ecae1", fontsize=10)

# Outputs.
box(8.0, 4.6, 3.1, 1.2, "Fixation ranking / probability\n(blind ROC-AUC 0.87)",
    "#fdae6b")
box(8.0, 3.0, 3.1, 1.1, "Calibrated uncertainty\nbootstrap CI",
    "#fdae6b")
box(8.0, 1.4, 3.1, 1.1, "Differentiable design\nserum inversion / cocktail",
    "#fcae91")

arrow(3.3, 5.4, 4.2, 4.6)
arrow(3.3, 3.1, 4.2, 4.0)
arrow(3.3, 1.1, 4.2, 3.6)
arrow(7.2, 4.7, 8.0, 5.1)
arrow(7.2, 4.3, 8.0, 3.5)
arrow(7.2, 3.8, 8.0, 1.9)

ax.text(5.75, 6.6,
        "EvoCast: mechanism-accessibility factorisation for prospective antiviral design",
        ha="center", fontsize=12.5, fontweight="bold")

fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig1_framework.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
