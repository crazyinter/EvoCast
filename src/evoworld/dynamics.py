"""Differentiable evolutionary dynamics: selection, mutation, drift and observation.

The state is a tensor of site-allele marginal frequencies with shape
(..., n_sites, n_amino) where the last dimension is a probability simplex. All
operators are differentiable so gradients can propagate through full rollouts
and through intervention-conditioned fitness values.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.distributions import Dirichlet


def build_mutation_matrix(mutation_rate: float, n_amino: int,
                          device: torch.device | None = None) -> torch.Tensor:
    """Symmetric site-level mutation matrix Q with off-diagonal rate mu."""
    q = torch.full((n_amino, n_amino), mutation_rate, device=device)
    q = q + torch.eye(n_amino, device=device) * (1.0 - mutation_rate * n_amino)
    return q


def selection_step(freq: torch.Tensor, fitness: torch.Tensor,
                   temperature: float = 1.0) -> torch.Tensor:
    """Replicator selection: weight alleles by exp(fitness) then renormalise."""
    weighted = freq * torch.exp(fitness / temperature)
    return weighted / weighted.sum(dim=-1, keepdim=True)


def mutation_step(freq: torch.Tensor, mutation_matrix: torch.Tensor) -> torch.Tensor:
    """Apply the mutator matrix Q on the right: x' = x Q."""
    return torch.matmul(freq, mutation_matrix)


def drift_step(freq: torch.Tensor, effective_population: float,
               sample: bool = True) -> torch.Tensor:
    """Differentiable finite-population drift via a reparameterised Dirichlet."""
    if not sample:
        return freq
    concentration = freq * effective_population
    dist = Dirichlet(concentration)
    return dist.rsample()


def rollout(initial_freq: torch.Tensor,
            fitness_seq: torch.Tensor,
            mutation_matrix: torch.Tensor,
            temperature: float = 1.0,
            effective_population: float | None = None,
            stochastic: bool = False) -> torch.Tensor:
    """Evolve frequencies forward.

    Parameters
    ----------
    initial_freq : (n_sites, n_amino)
    fitness_seq  : (T, n_sites, n_amino) per-step fitness values
    Returns a tensor (T+1, n_sites, n_amino) including the initial state.
    """
    states = [initial_freq]
    current = initial_freq
    for t in range(fitness_seq.shape[0]):
        selected = selection_step(current, fitness_seq[t], temperature)
        current = mutation_step(selected, mutation_matrix)
        if stochastic and effective_population is not None:
            current = drift_step(current, effective_population)
        states.append(current)
    return torch.stack(states, dim=0)


def dirichlet_multinomial_logprob(
    freq: torch.Tensor, counts: torch.Tensor, alpha: float
) -> torch.Tensor:
    """Approximate observation log-likelihood under Dirichlet-multinomial.

    A Dirichlet observation with concentration alpha*x models over-dispersed
    sampling of empirical frequencies. We score the empirical frequency directly.
    """
    concentration = freq * alpha
    dist = Dirichlet(concentration)
    empirical = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return dist.log_prob(empirical)


def gaussian_observation_nll(pred_freq: torch.Tensor,
                             obs_freq: torch.Tensor,
                             total: torch.Tensor) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL for empirical frequencies.

    Binomial sampling variance is p(1-p)/n; we use it as a soft observation
    variance so high-count bins are weighted more strongly.
    """
    variance = (pred_freq * (1.0 - pred_freq) / total.clamp_min(1.0)).clamp_min(1e-4)
    nll = 0.5 * ((obs_freq - pred_freq) ** 2 / variance
                 + torch.log(variance))
    return nll.sum(dim=-1)
