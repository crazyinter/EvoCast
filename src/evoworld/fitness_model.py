"""Neural fitness model: multi-view sequence/structure encoder with environment FiLM."""
from __future__ import annotations

import torch
import torch.nn as nn


class DilatedSequenceEncoder(nn.Module):
    """Stacked dilated 1-D convolutions over one-hot amino-acid sequence."""

    def __init__(self, n_amino: int, hidden_dim: int, n_layers: int,
                 kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.input_proj = nn.Conv1d(n_amino, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList()
        for layer in range(n_layers):
            dilation = 2 ** layer
            padding = dilation * (kernel_size - 1) // 2
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size,
                              padding=padding, dilation=dilation),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )

    def forward(self, seq_onehot: torch.Tensor) -> torch.Tensor:
        # seq_onehot: (n_sites, n_amino) -> (1, hidden, n_sites)
        h = self.input_proj(seq_onehot.t().unsqueeze(0))
        for block in self.blocks:
            h = h + block(h)
        return h.squeeze(0).t()  # (n_sites, hidden)


class StructureGNN(nn.Module):
    """Lightweight graph convolution over the residue contact graph."""

    def __init__(self, hidden_dim: int, n_layers: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(
                nn.ModuleDict({
                    "self": nn.Linear(hidden_dim, hidden_dim),
                    "neigh": nn.Linear(hidden_dim, hidden_dim),
                    "act": nn.GELU(),
                    "drop": nn.Dropout(dropout),
                })
            )

    def forward(self, h: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
        degree = contact.sum(dim=-1, keepdim=True).clamp_min(1.0)
        for layer in self.layers:
            aggregated = torch.matmul(contact, h) / degree
            h = h + layer["drop"](layer["act"](
                layer["self"](h) + layer["neigh"](aggregated)))
        return h


class FitnessModel(nn.Module):
    """Predicts per-site, per-allele fitness conditioned on the environment."""

    def __init__(self, config: dict, n_sites: int) -> None:
        super().__init__()
        m = config["model"]
        self.n_amino = config["n_amino"]
        hidden = m["hidden_dim"]
        env_dim = m["env_embed_dim"]

        self.sequence_encoder = DilatedSequenceEncoder(
            self.n_amino, hidden, m["num_conv_layers"],
            m["kernel_size"], m["dropout"])
        self.structure_gnn = StructureGNN(
            hidden, m["num_gnn_layers"], m["dropout"])
        self.view_gate = nn.Linear(2 * hidden, hidden)

        # Environment conditioning via FiLM.
        self.env_proj = nn.Sequential(
            nn.Linear(env_dim, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * hidden))
        self.fitness_head = nn.Linear(hidden, self.n_amino)

    def forward(self, seq_onehot: torch.Tensor, env: torch.Tensor,
                contact: torch.Tensor) -> torch.Tensor:
        seq_h = self.sequence_encoder(seq_onehot)
        struct_h = self.structure_gnn(seq_h, contact)
        combined = torch.cat([seq_h, struct_h], dim=-1)
        gate = torch.sigmoid(self.view_gate(combined))
        h = gate * seq_h + (1.0 - gate) * struct_h

        film = self.env_proj(env)
        gamma, beta = film.chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta
        return self.fitness_head(h)  # (n_sites, n_amino)
