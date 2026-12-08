"""Training losses for probabilistic heads (PyTorch). Metric versions live in forecast.eval.metrics."""

from __future__ import annotations

import math

import torch


def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood of y under N(mu, sigma^2)."""
    return (torch.log(sigma) + 0.5 * ((y - mu) / sigma) ** 2 + 0.5 * math.log(2 * math.pi)).mean()


def pinball(y: torch.Tensor, q: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Mean pinball loss. y: (..., ), q: (..., Q), levels: (Q,)."""
    diff = y.unsqueeze(-1) - q
    return torch.maximum(levels * diff, (levels - 1) * diff).mean()
