"""Smoke test the MEF filter on the first part of the all-time panel."""
import json
import os
import sys

import torch

torch.set_num_threads(4)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mech_env import MechanismEnvironment  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
p_start = config["position_start"]

blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel, dates, totals = blob["panel"].to(device), blob["dates"], blob["totals"]
# Use a 30-bin subset for the smoke test.
sub_panel = panel[:30]
sub_totals = totals[:30]

model = MechanismEnvironment(ROOT, len(reference), config["n_amino"],
                             p_start, device)
model.set_mutation_rate(config["dynamics"]["mutation_rate"])
means = model.filter(sub_panel, sub_totals, grad_steps=15)
print("filtered steps:", means.shape)

for idx in (0, 10, 20, 28):
    weights, scale = model.decode(means[idx])
    print(f"step {idx}: weights={weights.round(decimals=3).tolist()} "
          f"scale={scale.item():.3f}")

# Forecast from the last filtered state.
x = sub_panel[28]
z = means[28].to(device)
traj = model.forecast(x, z, horizon=4)
print("forecast shape:", tuple(traj.shape))
p_est = model.establishment_prob(
    z, x, horizon=4, mutation_rate=config["dynamics"]["mutation_rate"])
print("est max:", round(float(p_est.max()), 4),
      "mean:", round(float(p_est.mean()), 6))
print("SMOKE OK")
