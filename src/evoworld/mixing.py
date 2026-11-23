"""Differentiable sparse mixing of antibody fingerprints into an effective profile."""
from __future__ import annotations

import torch
import torch.nn as nn


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparse alternative to softmax that can output exact zeros."""
    z = logits.sort(dim=dim, descending=True).values
    k = torch.arange(1, z.shape[dim] + 1, device=z.device,
                     dtype=z.dtype)
    cumulative = z.cumsum(dim=dim)
    support = (1 + k * z) > cumulative
    rho = support.sum(dim=dim, keepdim=True)
    tau = (cumulative.gather(dim, rho - 1) - 1.0) / rho
    return (logits - tau).clamp_min(0.0)


class DifferentiableMixture(nn.Module):
    """Combine a fixed antibody fingerprint library with learned weights."""

    def __init__(self, antibody_library: torch.Tensor) -> None:
        super().__init__()
        # library: (n_antibodies, n_features)
        self.register_buffer("library", antibody_library)
        self.logits = nn.Parameter(torch.zeros(antibody_library.shape[0]))

    def weights(self) -> torch.Tensor:
        return sparsemax(self.logits)

    def effective_profile(self, logits: torch.Tensor | None = None
                          ) -> torch.Tensor:
        if logits is None:
            w = self.weights()
        else:
            w = sparsemax(logits)
        return torch.matmul(w, self.library)  # (n_features,)

    def profile_from_weights(self, weights: torch.Tensor) -> torch.Tensor:
        return torch.matmul(weights, self.library)
