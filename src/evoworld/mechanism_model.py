"""Mechanism-anchored fitness: fixed DMS effect tables with smooth time weights."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SmoothTimeWeights(nn.Module):
    """Low-degree-of-freedom spline weights over normalised time."""

    def __init__(self, n_effects: int, n_basis: int = 5) -> None:
        super().__init__()
        self.n_effects = n_effects
        self.n_basis = n_basis
        self.coeff = nn.Parameter(torch.zeros(n_effects, n_basis))
        # Gaussian radial basis centres spread across the normalised range.
        self.register_buffer("centres",
                             torch.linspace(-1.6, 1.6, n_basis))
        self.register_buffer("lengthscale", torch.tensor(0.7))

    def basis(self, date_norm: torch.Tensor) -> torch.Tensor:
        d = date_norm.view(-1, 1)
        return torch.exp(-0.5 * ((d - self.centres) / self.lengthscale) ** 2)

    def forward(self, date_norm: torch.Tensor) -> torch.Tensor:
        b = self.basis(date_norm).to(self.coeff.dtype)  # (1, n_basis)
        raw = torch.matmul(self.coeff, b.t()).squeeze(1)  # (n_effects,)
        return torch.softmax(raw, dim=0)


class MechanismAnchoredFitness(nn.Module):
    """Combine fixed DMS effect tables using environment-specific weights."""

    def __init__(self, effect_tables: torch.Tensor) -> None:
        super().__init__()
        # effect_tables: (n_effects, n_sites, n_amino)
        self.register_buffer("effect_tables", effect_tables)
        self.weights = SmoothTimeWeights(effect_tables.shape[0])

    def fitness(self, date_norm: torch.Tensor) -> torch.Tensor:
        w = self.weights(date_norm)  # (n_effects,)
        return (w.view(-1, 1, 1) * self.effect_tables).sum(0)

    def forward(self, date_norm: torch.Tensor) -> torch.Tensor:
        return self.fitness(date_norm)
