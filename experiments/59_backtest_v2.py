"""Clean prospective design backtest: 9-antibody greedy cover, real 2023-2026 events."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.amino import AA_ORDER  # noqa: E402
from evoworld.evocast import accessibility  # noqa: E402
from evoworld.intervention import antibody_profile  # noqa: E402
from evoworld.mechanism_fitness import mechanism_fitness  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = json.load(open(os.path.join(ROOT, "configs", "config.json")))
p_start = config["position_start"]
reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
n_sites, n_amino = len(reference), config["n_amino"]
blob = torch.load(os.path.join(ROOT, "data", "processed", "alltime_panel.pt"),
                  weights_only=False)
panel, dates = blob["panel"].numpy(), blob["dates"]
cut22 = int(np.argmin(np.abs(np.array(dates) - 2022.95)))
present22, wt22 = panel[cut22], panel[cut22].argmax(-1)

# Real future events: non-synonymous, rare at freeze, majority later.
real_events = []
for s in range(n_sites):
    for a in range(n_amino):
        if a == wt22[s] or AA_ORDER[a] == reference[s]:
            continue
        if present22[s, a] < 0.15 and panel[cut22 + 1:, s, a].max() >= 0.5:
            real_events.append((s, a))
print("real future events:", len(real_events))

# Antibody library.
escape_df = pd.read_csv(os.path.join(
    ROOT, "data", "raw", "rbd_variants", "escape_data.csv"), low_memory=False)
antibodies = escape_df[escape_df["condition_type"] == "antibody"
                       ]["condition"].unique()
rng = np.random.default_rng(0)
ab_sample = rng.choice(antibodies, size=120, replace=False)
profiles = np.stack([
    antibody_profile(escape_df, c, p_start, n_sites, n_amino)
    .numpy() for c in ab_sample])
# Per-antibody "escape" threshold = 90th percentile over candidate states.
flat_states = np.array([s * n_amino + a for s, a in real_events])
lib = torch.tensor(profiles.reshape(120, -1)[:, flat_states],
                   dtype=torch.float32, device=device)
thr = torch.quantile(lib, 0.9, dim=1)  # (120,)


def escaped_weight_fraction(w):
    """Fraction of cocktail weight whose antibody is escaped by each real event."""
    escape_mat = lib >= thr.reshape(-1, 1)      # (120, n_events)
    per_event = (w.reshape(-1, 1) * escape_mat).sum(0)
    return float(per_event.mean())


# Forecast high-risk states (EvoCast) to drive the greedy design.
fit, _ = mechanism_fitness(ROOT, n_sites, n_amino, p_start)
history = panel[max(0, cut22 - 12):cut22 + 1]
acc_b = np.broadcast_to(accessibility(history).reshape(-1, 1),
                        (n_sites, n_amino))


def z(a):
    return (a - a.mean()) / (a.std() + 1e-9)


evocast = z(fit) + z(acc_b)
cand = [(s, a) for s in range(n_sites) for a in range(n_amino)
        if a != wt22[s] and present22[s, a] < 0.15
        and AA_ORDER[a] != reference[s]]
pred_idx = np.array([s * n_amino + a for s, a in
                     sorted(cand, key=lambda k: -evocast[k[0], k[1]])[:60]])
pred_lib = torch.tensor(profiles.reshape(120, -1)[:, pred_idx], device=device)

# Greedy cardinality-9 selection: minimise predicted escape, decorrelate epitopes.
selected = []
for _ in range(9):
    best, best_score = None, np.inf
    cur = set(selected)
    for j in range(120):
        if j in cur:
            continue
        trial = list(cur) + [j]
        w = torch.zeros(120, device=device)
        w[trial] = 1.0 / len(trial)
        score = float(pred_lib[trial].mean(0).mean())
        # Decorrelation: penalise profile similarity to already selected.
        if selected:
            corr = np.mean([abs(np.corrcoef(profiles[j].ravel(),
                                            profiles[k].ravel())[0, 1])
                            for k in selected])
            score += 0.3 * corr
        if score < best_score:
            best, best_score = j, score
    selected.append(best)
w9 = torch.zeros(120, device=device)
w9[selected] = 1.0 / 9
print("designed 9-antibody cocktail:", [ab_sample[j] for j in selected])

# Backtest on real events vs baselines.
with torch.no_grad():
    r9 = escaped_weight_fraction(w9)
    we = torch.full((120,), 1 / 120, device=device)
    re = escaped_weight_fraction(we)
    rs = [escaped_weight_fraction(torch.eye(120, device=device)[j])
          for j in range(120)]
    rrand = []
    for _ in range(200):
        pick = rng.choice(120, 9, replace=False)
        ww = torch.zeros(120, device=device)
        ww[pick] = 1 / 9
        rrand.append(escaped_weight_fraction(ww))
print("escaped weight fraction on REAL events:")
print("  designed 9:", round(r9, 4), " equal 120:", round(re, 4),
      " best single:", round(min(rs), 4),
      " random9 mean:", round(float(np.mean(rrand)), 4),
      " random9 best:", round(float(np.min(rrand)), 4))
pd.DataFrame({"strategy": ["designed9", "equal120", "best_single",
                           "random9_mean", "random9_best"],
              "escaped_weight": [r9, re, min(rs), float(np.mean(rrand)),
                                 float(np.min(rrand))]}).to_csv(
    os.path.join(ROOT, "results", "tables", "design_backtest.csv"), index=False)
