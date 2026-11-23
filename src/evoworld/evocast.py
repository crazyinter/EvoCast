"""EvoCast: mechanism-accessibility factorisation for prospective forecasting.

The two transferable, low-correlation signals are:

* mechanism fitness ``f_{i,a}``: an allele-level intrinsic effect from DMS
  (binding, expression, escape), defined for mutations never observed;
* evolutionary accessibility ``a_i``: a site-level empirical-Bayes estimate of
  how readily a site moves, built from the historical non-WT mass with a Beta
  shrinkage so poorly sampled sites are pulled toward the global mean.

The two orthogonal terms are combined after standardisation. No future
frequency, calendar-trend extrapolation or free parameter fitted to the
outcome enters the forecast.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from .mechanism_fitness import mechanism_fitness


def _z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


def accessibility(history, prior_strength=5.0):
    """Beta-shrunk per-site non-WT mass over the historical panel."""
    hist = np.asarray(history)
    n_sites = hist.shape[1]
    wt0 = hist[0].argmax(-1)
    global_mean = np.mean([
        1 - hist[:, s, wt0[s]].mean() for s in range(n_sites)])
    out = np.zeros(n_sites)
    for s in range(n_sites):
        observed = 1 - hist[:, s, wt0[s]].mean()
        n = hist.shape[0]
        # Empirical Bayes shrinkage toward the global mean.
        out[s] = (n * observed + prior_strength * global_mean) / (
            n + prior_strength)
    return out


class EvoCastModel:
    """Load the fixed mechanism and score candidates at a given cut."""

    def __init__(self, root, n_sites, n_amino, position_start):
        fit, _ = mechanism_fitness(root, n_sites, n_amino, position_start)
        self.fit = fit
        self.n_sites, self.n_amino = n_sites, n_amino

    def score(self, history):
        """Return a (n_sites, n_amino) standardised ranking score."""
        acc = accessibility(history)
        acc_b = np.broadcast_to(acc.reshape(-1, 1),
                                (self.n_sites, self.n_amino))
        return _z(self.fit) + _z(acc_b)

    def calibrated_probability(self, history, isotonic=None):
        """Optionally map the ranking score to a calibrated probability."""
        score = self.score(history)
        if isotonic is None:
            return score
        return isotonic.transform(score.ravel()).reshape(score.shape)
