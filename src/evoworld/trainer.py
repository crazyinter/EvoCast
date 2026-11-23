"""Training loop for the differentiable evolutionary world model.

A small time-conditioned MLP generates the environment vector at each step, so
environments are defined for both observed dates and extrapolated future dates.
Training uses teacher-forced rolling windows; evaluation uses free rollouts.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .dynamics import (
    build_mutation_matrix,
    gaussian_observation_nll,
    mutation_step,
    selection_step,
)


class TimeEnvironment(nn.Module):
    """Map a normalised decimal date to an environment embedding."""

    def __init__(self, env_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, env_dim), nn.GELU(),
            nn.Linear(env_dim, env_dim))

    def forward(self, date: torch.Tensor) -> torch.Tensor:
        date = date.float()
        scale = torch.stack([torch.sin(date * 6.283),
                             torch.cos(date * 6.283)])
        return self.mlp(scale)


def window_rollout(model, environment, contact, seq_onehot, initial_freq,
                   dates, mutation_matrix, temperature,
                   intervention: torch.Tensor | None = None) -> torch.Tensor:
    """Free/teacher rollout from a given initial state over the supplied dates."""
    current = initial_freq
    states = []
    for date in dates:
        env = environment(date)
        if intervention is not None:
            env = env + intervention
        fitness = model(seq_onehot, env, contact)
        current = mutation_step(
            selection_step(current, fitness, temperature), mutation_matrix)
        states.append(current)
    return torch.stack(states, dim=0)


def train_model(data, config, device, verbose: bool = True):
    """Train one world-model instance and return (model, environment, history)."""
    model_config = config["model"]
    train_config = config["training"]
    dyn_config = config["dynamics"]

    from .fitness_model import FitnessModel
    model = FitnessModel(config, data.n_sites).to(device)
    environment = TimeEnvironment(model_config["env_embed_dim"]).to(device)

    mutation_matrix = build_mutation_matrix(
        dyn_config["mutation_rate"], config["n_amino"], device)
    panel = data.panel.to(device)
    totals = data.totals.to(device)
    dates = data.dates.to(device)
    date_norm = (dates - dates.mean()) / dates.std()
    contact = data.contact.to(device)
    seq_onehot = data.seq_onehot.to(device)
    horizon = 4

    params = list(model.parameters()) + list(environment.parameters())
    optimizer = torch.optim.Adam(
        params, lr=train_config["lr"],
        weight_decay=train_config["weight_decay"])

    history = []
    n_time = panel.shape[0]
    for epoch in range(train_config["epochs"]):
        optimizer.zero_grad()
        total_nll = torch.tensor(0.0, device=device)
        n_windows = 0
        for start in range(n_time - 1):
            h = min(horizon, n_time - start - 1)
            pred = window_rollout(
                model, environment, contact, seq_onehot, panel[start],
                date_norm[start + 1:start + 1 + h], mutation_matrix,
                model_config["temperature"])
            target = panel[start + 1:start + 1 + h]
            win_total = totals[start + 1:start + 1 + h].view(h, 1, 1)
            total_nll = total_nll + gaussian_observation_nll(
                pred, target, win_total).mean()
            n_windows += 1
        loss = total_nll / max(n_windows, 1)
        loss.backward()
        nn.utils.clip_grad_norm_(params, train_config["grad_clip"])
        optimizer.step()
        history.append(float(loss.item()))
        if verbose and (epoch % 20 == 0 or epoch == train_config["epochs"] - 1):
            print(f"epoch {epoch:4d}  obs_nll {loss.item():.4f}")
    return model, environment, history
