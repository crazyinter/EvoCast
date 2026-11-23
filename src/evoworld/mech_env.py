"""Mechanism-environment factorisation (MEF): a differentiable state-space model.

The predictive information is split into three identifiable objects:

* a fixed mechanism kernel ``m_{i,a} = (bind, expr, escape)`` measured by DMS and
  therefore defined for mutations never observed at high frequency;
* a low-dimensional latent environment ``z_t`` that controls how the mechanisms
  are weighted and the overall selection strength, estimated online by recursive
  filtering (only past and present are used) and propagated as a random walk;
* irreducible stochastic establishment, scored with a branching-process layer.

The environment is four-dimensional and smooth, so the model never extrapolates
a high-dimensional site fitness through the calendar (the failure mode of the
temporal model). Allele directions are always anchored to the fixed mechanism.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .dynamics import build_mutation_matrix, mutation_step, selection_step
from .mechanism_fitness import build_effect_arrays
from .mechanism_fitness import _standardize


def default_env_logits(weights=(0.4, 0.3, 0.3)):
    """Logits whose softmax recovers the fixed v1 weights."""
    w = torch.tensor(weights, dtype=torch.float32)
    return torch.log(w)


class MechanismEnvironment:
    """Filtering, forecasting and establishment for the MEF model."""

    def __init__(self, root, n_sites, n_amino, position_start, device,
                 process_noise=0.02, init_scale_logit=0.0):
        bind, expr, escape = build_effect_arrays(
            root, n_sites, n_amino, position_start)
        bind = torch.tensor(_standardize(bind), dtype=torch.float32)
        expr = torch.tensor(_standardize(expr), dtype=torch.float32)
        escape = torch.tensor(_standardize(escape), dtype=torch.float32)
        # mechanism: (3, n_sites, n_amino)
        self.mechanism = torch.stack([bind, expr, escape], dim=0).to(device)
        self.device = device
        self.n_amino = n_amino
        self.process_noise = process_noise
        logits = default_env_logits()
        self.mu = torch.cat([logits, torch.tensor([init_scale_logit])]).to(device)
        # diagonal posterior variance
        self.post_var = torch.full((4,), 0.25, device=device)
        self.q = build_mutation_matrix(1e-5, n_amino, device)

    def set_mutation_rate(self, rate):
        self.q = build_mutation_matrix(rate, self.n_amino, self.device)

    def decode(self, z):
        """Return (weights (3,), selection scale (scalar))."""
        weights = F.softmax(z[:3], dim=0)
        scale = torch.exp(z[3]).clamp(0.05, 8.0)
        return weights, scale

    def fitness(self, z):
        weights, scale = self.decode(z)
        # weighted sum over the three mechanism channels
        w = weights.view(3, 1, 1)
        return scale * (w * self.mechanism).sum(dim=0)

    def one_step(self, x, z, temperature=1.0):
        f = self.fitness(z)
        return mutation_step(selection_step(x, f, temperature), self.q)

    def observation_nll(self, pred, target, total):
        """Heteroscedastic Gaussian NLL, averaged to balance the 4-D prior."""
        t = torch.as_tensor(total, device=self.device).clamp_min(1.0)
        var = (pred * (1 - pred) / t).clamp_min(1e-4)
        return (0.5 * ((target - pred) ** 2 / var + torch.log(var))).mean()

    def filter(self, panel, totals, temperature=1.0, grad_steps=20, lr=0.05):
        """Run recursive (online) MAP filtering over the historical panel."""
        means = []
        for t in range(panel.shape[0] - 1):
            # Prediction step: random walk inflates the prior variance.
            prior_var = self.post_var + self.process_noise
            z = self.mu.clone().detach().requires_grad_(True)
            x = panel[t]
            target = panel[t + 1]
            optim = torch.optim.Adam([z], lr=lr)
            prec = (1.0 / prior_var)
            for _ in range(grad_steps):
                optim.zero_grad()
                pred = self.one_step(x, z, temperature)
                like = self.observation_nll(pred, target, totals[t + 1])
                prior = (prec * (z - self.mu) ** 2).mean()
                (like + prior).backward()
                optim.step()
            with torch.no_grad():
                self.mu = z.detach().clone()
                # Laplace-style variance shrink, bounded for stability.
                info = prec + 1.0
                self.post_var = (1.0 / info).clamp(0.02, 1.0)
            means.append(self.mu.detach().cpu().clone())
        return torch.stack(means, dim=0)

    def forecast(self, x, z, horizon, temperature=1.0):
        """Roll forward with the environment held at the filtered value."""
        states = [x]
        cur = x
        with torch.no_grad():
            for _ in range(horizon):
                cur = self.one_step(cur, z, temperature)
                states.append(cur)
        return torch.stack(states, dim=0)

    def establishment_prob(self, z, x, horizon, mutation_rate,
                           ne=5000, temperature=1.0):
        """Branching-process per-step establishment probability per allele.

        Haldane establishment for a beneficial allele, p_est ~ 2s (s small),
        combined with the mutational arrival rate over the forecast window.
        Returns a (n_sites, n_amino) window establishment probability.
        """
        f = self.fitness(z)
        # per-step relative advantage against the currently dominant allele
        dominant = x.argmax(dim=-1)
        base = f.gather(1, dominant.unsqueeze(1))  # (n_sites, 1)
        s = (f - base).clamp_min(0)
        p_step = (1 - torch.exp(-2 * s)).clamp(0, 0.5)
        p_window = 1 - (1 - mutation_rate * p_step) ** horizon
        return p_window

    def fixation_probability(self, z, x, ne=5000, s_scale=0.02):
        """Diffusion-process fixation probability from current frequency.

        Moran/diffusion result P_fix(p) = (1-exp(-2 Ne s p))/(1-exp(-2 Ne s)),
        where s is the per-generation advantage and p the current frequency.
        The mechanism log-fitness gap is mapped to per-generation s by s_scale,
        a single globally calibrated nuisance parameter.
        """
        f = self.fitness(z)
        dominant = x.argmax(dim=-1)
        base = f.gather(1, dominant.unsqueeze(1))
        s_gap = (f - base) * s_scale
        p = x.clamp_min(1e-6)
        num = 1 - torch.exp(-2 * ne * s_gap * p)
        den = 1 - torch.exp(-2 * ne * s_gap)
        # Beneficial alleles use the diffusion formula; deleterious get a small
        # frequency-based value so the output remains a proper probability.
        beneficial = (s_gap > 1e-8).float()
        pfix_benef = num / den.clamp_min(1e-8)
        pfix_dele = (p * torch.exp(2 * ne * s_gap * (1 - p))).clamp_max(0.5)
        return (beneficial * pfix_benef + (1 - beneficial) * pfix_dele).clamp(0, 1)
