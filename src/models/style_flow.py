"""Unconditional flow over one encoder's style tokens: log p(style), human only.

The 8 style tokens are flattened (2048-d), standardized, and rotated onto the
whitened principal axes of the training set, so the flow *starts* as the
full-covariance Gaussian of scripts/compare_latents.py and training can only
refine it.

Training inputs carry a little Gaussian noise. The bottleneck ends in a
LayerNorm, so every token satisfies one exact linear constraint: the tokens lie
on a lower-dimensional surface, on which a density can grow without bound, and a
flow would spend its capacity (and its score) there. With noise of variance s in
standardized units the inputs' covariance is (1 - s) R + s I, exactly the
shrunk covariance the Gaussian uses, and the likelihood is bounded. Scoring
adds no noise.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.config import NsfConfig
from src.models.flow import build_nsf


class StyleFlow(nn.Module):
    def __init__(self, features: int, config: NsfConfig, noise: float = 0.01) -> None:
        super().__init__()
        if not 0 < noise < 1:
            raise ValueError("noise must be in (0, 1)")
        self.features = features
        self.noise = noise
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("std", torch.ones(features))
        self.register_buffer("rotation", torch.eye(features))
        self.register_buffer("log_det", torch.zeros(()))
        self.flow = build_nsf(features, 0, config)

    @torch.no_grad()
    def set_moments(self, mean: torch.Tensor, cov: torch.Tensor) -> None:
        """Training-set mean and covariance (fp64) of the flattened tokens."""
        std = cov.diagonal().clamp_min(1e-10).sqrt()
        corr = cov / std[:, None] / std[None, :]
        values, vectors = torch.linalg.eigh(0.5 * (corr + corr.T))
        values = (1 - self.noise) * values.clamp_min(0) + self.noise
        # the coupling layers split the features into a first and a second half:
        # alternate the axes, so that both halves hold large and small components
        order = torch.arange(self.features - 1, -1, -1, device=cov.device)
        order = torch.cat([order[::2], order[1::2]])
        rotation = vectors[:, order] / values[order].sqrt()
        self.mean.copy_(mean)
        self.std.copy_(std)
        self.rotation.copy_(rotation)
        self.log_det.copy_(-std.log().sum() - 0.5 * values.log().sum())

    def whiten(self, tokens: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """(B, n_tokens, token_dim) -> (B, F); `noise`: standard normal (B, F), or None."""
        x = (tokens.flatten(1) - self.mean) / self.std * math.sqrt(1 - self.noise)
        if noise is not None:
            x = x + math.sqrt(self.noise) * noise
        return x @ self.rotation

    def flow_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return self.flow().log_prob(z) + self.log_det

    def gaussian_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        constant = 0.5 * self.features * math.log(2 * math.pi)
        return -0.5 * (z**2).sum(1) - constant + self.log_det

    def log_probs(
        self, tokens: torch.Tensor, noise: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        z = self.whiten(tokens, noise)
        return {"flow": self.flow_log_prob(z), "gaussian": self.gaussian_log_prob(z)}
