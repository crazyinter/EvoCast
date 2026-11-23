"""Figure 1: EvoWorld framework schematic (data flow and components)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.set_xlim(0, 11)
ax.set_ylim(0, 7)
ax.axis("off")


def box(x, y, w, h, text, color, fontsize=10):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.08,rounding_size=0.12",
                           facecolor=color, edgecolor="#333333", lw=1.2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize)


def arrow(x1, y1, x2, y2, color="#333333"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=14,
                                 lw=1.4, color=color))


# Inputs (left column).
box(0.3, 5.2, 2.5, 0.9, "Deep mutational scanning\n(ACE2 binding / expression)",
    "#c6dbef")
box(0.3, 3.9, 2.5, 0.9, "Antibody escape library\n(1,535 antibodies)",
    "#c6dbef")
box(0.3, 2.6, 2.5, 0.9, "Current viral population\n(site-allele frequencies)",
    "#c6dbef")

# Mechanism core.
box(3.5, 4.5, 2.7, 1.6, "Mechanism effect tables\n(bind, expr, escape)\nstandardised",
    "#9ecae1")
box(3.5, 2.7, 2.7, 1.1, "Mechanism-anchored fitness\nf = weighted combination",
    "#9ecae1")

# Differentiable engine.
box(7.0, 3.0, 3.5, 2.4,
    "Differentiable evolutionary engine\n\nreplicator selection\n+ mutation matrix rollout",
    "#6baed6", fontsize=10.5)

# Outputs.
box(7.0, 1.2, 1.65, 1.1, "Forecast trajectories\n+ fixation events",
    "#fdae6b")
box(8.85, 1.2, 1.65, 1.1, "Ensemble UQ\n+ calibration",
    "#fdae6b")
box(7.0, 5.9, 3.5, 0.9, "Differentiable mixing \u2192 cocktail optimisation",
    "#fcae91")

# Arrows.
arrow(2.8, 5.65, 3.5, 5.5)
arrow(2.8, 4.35, 3.5, 5.0)
arrow(2.8, 3.05, 3.5, 3.25)
arrow(6.2, 5.3, 7.0, 4.6)
arrow(6.2, 3.25, 7.0, 3.6)
arrow(8.75, 3.0, 8.75, 2.3)
arrow(7.8, 5.4, 7.8, 5.9)
arrow(6.2, 3.0, 7.0, 1.9)

ax.text(5.5, 6.75, "EvoWorld: mechanism-anchored differentiable evolutionary world model",
        ha="center", fontsize=13, fontweight="bold")

fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig1_framework.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
