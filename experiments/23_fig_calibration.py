"""Calibration reliability diagram and uncertainty-error relationship."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, "results", "tables",
                              "mechanism_uq.csv"))
prob = df["prob"].values
label = df["label"].values
variance = df["variance"].values

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

# Reliability diagram with adaptive quantile bins.
n_bins = 10
quantiles = np.quantile(prob, np.linspace(0, 1, n_bins + 1))
quantiles[0] -= 1e-6
quantiles[-1] += 1e-6
bin_id = np.digitize(prob, quantiles) - 1
mean_pred, emp_freq, counts = [], [], []
for b in range(n_bins):
    m = bin_id == b
    if m.sum():
        mean_pred.append(prob[m].mean())
        emp_freq.append(label[m].mean())
        counts.append(m.sum())

ax = axes[0]
ax.plot([0, max(mean_pred)], [0, max(mean_pred)], "--", color="black",
        label="Perfect calibration")
ax.plot(mean_pred, emp_freq, "o-", color="#2c7fb8",
        label="EvoWorld mechanism")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed event frequency")
ax.set_title("Reliability diagram (blind test)")
ax.legend(frameon=False)
ax.grid(alpha=0.25)

# Uncertainty vs absolute error: bin by variance.
ax = axes[1]
order = np.argsort(variance)
sorted_var = variance[order]
sorted_err = np.abs(prob - label)[order]
group = 12
g_var, g_err = [], []
for i in range(0, len(sorted_var), group):
    g_var.append(sorted_var[i:i + group].mean())
    g_err.append(sorted_err[i:i + group].mean())
ax.plot(g_var, g_err, "s-", color="#d95f0e")
ax.set_xlabel("Predicted variance (ensemble of scenarios)")
ax.set_ylabel("Mean absolute error")
ax.set_title("Uncertainty predicts error")
ax.grid(alpha=0.25)

fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "fig4_calibration.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
