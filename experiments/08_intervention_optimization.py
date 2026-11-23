"""End-to-end differentiable design of an antibody cocktail against escape."""
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.dynamics import build_mutation_matrix, mutation_step, selection_step  # noqa: E402
from evoworld.intervention import antibody_profile  # noqa: E402
from evoworld.mixing import sparsemax  # noqa: E402


def rollout_under_weights(w, library, initial_freq, model, environment,
                          data, config, device, horizon, dates_norm):
    """Differentiable rollout; cocktail profile is a function of weights."""
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], config["n_amino"], device)
    profile = torch.matmul(w, library).view(data.n_sites, config["n_amino"])
    current = initial_freq
    for h in range(horizon):
        date = dates_norm[min(h, len(dates_norm) - 1)]
        env = environment(date)
        intrinsic = model(data.seq_onehot.to(device), env,
                          data.contact.to(device))
        fitness = intrinsic + 2.0 * profile
        current = mutation_step(
            selection_step(current, fitness,
                           config["model"]["temperature"]), q)
    return current, profile


def risk_objective(final_freq, hotspot_sites):
    """Aggregate mutant mass at known antigenic hotspot sites."""
    risk = 0.0
    for site in hotspot_sites:
        # Risk = total non-wildtype mass at the hotspot.
        wt = torch.argmax(final_freq[site])
        risk = risk + (1.0 - final_freq[site, wt])
    return risk / len(hotspot_sites)


def main() -> None:
    n_sites, n_amino, p_start = 201, 20, 331
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh) if False else None
    import json
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)

    from evoworld.dataset import EvoWorldData  # noqa: E402
    from evoworld.fitness_model import FitnessModel  # noqa: E402
    from evoworld.trainer import TimeEnvironment  # noqa: E402
    data = EvoWorldData(ROOT, config)
    model = FitnessModel(config, n_sites).to(device)
    environment = TimeEnvironment(config["model"]["env_embed_dim"]).to(device)
    ckpt = torch.load(os.path.join(ROOT, "checkpoints", "evoworld_full.pt"),
                      map_location=device)
    model.load_state_dict(ckpt["model"])
    environment.load_state_dict(ckpt["environment"])
    model.eval()
    environment.eval()

    escape_df = pd.read_csv(os.path.join(
        ROOT, "data", "raw", "rbd_variants", "escape_data.csv"),
        low_memory=False)
    antibodies = escape_df[escape_df["condition_type"] == "antibody"
                           ]["condition"].unique()
    rng = np.random.default_rng(0)
    ab_sample = rng.choice(antibodies, size=120, replace=False)
    library = torch.tensor(np.stack([
        antibody_profile(escape_df, c, p_start, n_sites, n_amino)
        .numpy().flatten() for c in ab_sample]), dtype=torch.float32,
        device=device)

    dates_norm = ((data.dates - data.dates.mean()) / data.dates.std()
                  ).to(device)
    initial = data.panel[0].to(device)
    hotspot_sites = [p - p_start for p in [417, 439, 452, 478, 484, 501]]
    horizon = 6

    logits = torch.nn.Parameter(torch.zeros(120, device=device))
    optimizer = torch.optim.Adam([logits], lr=0.05)
    for _ in range(200):
        optimizer.zero_grad()
        w = sparsemax(logits)
        final, _ = rollout_under_weights(
            w, library, initial, model, environment, data, config,
            device, horizon, dates_norm)
        loss = risk_objective(final, hotspot_sites)
        loss.backward()
        optimizer.step()
    optimized_risk = float(loss.item())

    # Baselines: equal-weight, single best antibody, random search.
    with torch.no_grad():
        equal_w = torch.full((120,), 1.0 / 120, device=device)
        equal_final, _ = rollout_under_weights(
            equal_w, library, initial, model, environment, data, config,
            device, horizon, dates_norm)
        equal_risk = float(risk_objective(equal_final, hotspot_sites))

        random_risks = []
        for _ in range(50):
            rw = torch.softmax(torch.randn(120, device=device), dim=0)
            rf, _ = rollout_under_weights(
                rw, library, initial, model, environment, data, config,
                device, horizon, dates_norm)
            random_risks.append(float(risk_objective(rf, hotspot_sites)))

    chosen = (sparsemax(logits) > 1e-4)
    chosen_names = [ab_sample[i] for i in range(120) if bool(chosen[i])]
    print("optimized hotspot risk:", round(optimized_risk, 4))
    print("equal-weight risk:", round(equal_risk, 4))
    print("random search risk: mean", round(float(np.mean(random_risks)), 4),
          "best", round(float(np.min(random_risks)), 4))
    print("cocktail size:", len(chosen_names))
    print("selected antibodies:", chosen_names)
    pd.DataFrame({
        "method": ["gradient", "equal_weight", "random_best"],
        "risk": [optimized_risk, equal_risk, float(np.min(random_risks))]}
    ).to_csv(os.path.join(ROOT, "results", "tables",
                          "intervention_optimization.csv"), index=False)


if __name__ == "__main__":
    main()
