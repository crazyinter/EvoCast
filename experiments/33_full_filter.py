"""Run the MEF filter on the full all-time panel and inspect the environment."""
import json
import os
import sys

import torch

torch.set_num_threads(4)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.mech_env import MechanismEnvironment  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
p_start = config["position_start"]
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel = blob["panel"].to(device)
dates, totals = blob["dates"], blob["totals"]

model = MechanismEnvironment(ROOT, len(reference), config["n_amino"],
                             p_start, device)
model.set_mutation_rate(config["dynamics"]["mutation_rate"])
means = model.filter(panel, totals, grad_steps=15)

# Print environment at selected times.
for idx in (0, 12, 24, 36, 48, 60, 72, means.shape[0] - 1):
    if idx >= means.shape[0]:
        continue
    weights, scale = model.decode(means[idx])
    print(f"step {idx:2d} date~{dates[idx]:.2f}: "
          f"bind={weights[0]:.3f} expr={weights[1]:.3f} "
          f"escape={weights[2]:.3f} scale={scale:.3f}")

torch.save({"means": means, "dates": dates},
           os.path.join(ROOT, "checkpoints", "mef_full_filter.pt"))
print("saved full filter")
