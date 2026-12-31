"""Contrastive-only content probe: cached MERT -> linear layer or small MLP -> embedding.

The smallest model that can answer whether MERT features can be mapped to a space
where two covers playing the same passage are close (experiments.md, section 37). No
Transformer, no bottleneck tokens, no decoder, and one loss, SupCon on the output.

Input: the (25, 1024) time-mean-pooled hidden states of one 20 s window. As in
src/models/mert_probe.py, each layer is standardized with fixed training-set
statistics and one softmax vector of 25 trainable weights mixes them. Then
`n_layers` linear layers, with a GELU between them:

    n_layers = 1    1024 -> embed_dim
    n_layers = 2    1024 -> hidden_dim -> embed_dim

With one layer the width of the output adds no capacity beyond 1024: the cosine
similarity of W x depends on W only through W^T W, a 1024 x 1024 matrix. The
default 8 x 1024 matters from two layers on.
"""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import nn


class ContentProbe(nn.Module):
    """(B, L, D) pooled hidden states -> (B, embed_dim), not normalized."""

    def __init__(
        self,
        n_hidden_states: int,
        dim: int,
        embed_dim: int = 8 * 1024,
        n_layers: int = 1,
        hidden_dim: int = 2048,
    ) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_hidden_states))  # uniform mix at init
        self.register_buffer("layer_mean", torch.zeros(n_hidden_states, dim))
        self.register_buffer("layer_std", torch.ones(n_hidden_states, dim))
        widths = [dim] + [hidden_dim] * (n_layers - 1) + [embed_dim]
        layers: list[nn.Module] = []
        for width_in, width_out in pairwise(widths):
            if layers:
                layers.append(nn.GELU())
            layers.append(nn.Linear(width_in, width_out))
        self.net = nn.Sequential(*layers)

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=0)

    def standardize(self, pooled: torch.Tensor) -> torch.Tensor:
        return (pooled - self.layer_mean) / self.layer_std

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        mix = torch.einsum("bld,l->bd", self.standardize(pooled), self.weights())
        return self.net(mix)
