"""Baselines that use the same observations without the differentiable dynamics.

All baselines emit a horizon-long frequency panel with the same shape as the
world model, so every evaluation metric is directly comparable.
"""
from __future__ import annotations

import numpy as np
import torch


def persistence_forecast(panel: torch.Tensor, start: int, horizon: int
                         ) -> torch.Tensor:
    """No-change baseline: future frequencies equal the current state."""
    return torch.stack([panel[start] for _ in range(horizon)], dim=0)


def linear_trend_forecast(panel: torch.Tensor, start: int, horizon: int,
                          window: int = 4) -> torch.Tensor:
    """Extrapolate a per-allele linear trend fitted on recent bins."""
    lo = max(0, start - window + 1)
    history = panel[lo:start + 1].numpy()
    steps = np.arange(history.shape[0])
    future_steps = np.arange(1, horizon + 1) + (history.shape[0] - 1)
    predictions = np.zeros((horizon, panel.shape[1], panel.shape[2]))
    for site in range(panel.shape[1]):
        for allele in range(panel.shape[2]):
            y = history[:, site, allele]
            slope, intercept = np.polyfit(steps, y, 1)
            predictions[:, site, allele] = intercept + slope * future_steps
    predictions = np.clip(predictions, 0.0, 1.0)
    predictions = predictions / predictions.sum(axis=-1, keepdims=True)
    return torch.tensor(predictions, dtype=torch.float32)


def mean_reversion_forecast(panel: torch.Tensor, start: int, horizon: int,
                            window: int = 4) -> torch.Tensor:
    """Predict convergence toward the recent average frequency."""
    lo = max(0, start - window + 1)
    average = panel[lo:start + 1].mean(dim=0)
    current = panel[start]
    predictions = []
    for h in range(horizon):
        blend = 0.4
        current = (1 - blend) * current + blend * average
        predictions.append(current)
    return torch.stack(predictions, dim=0)
