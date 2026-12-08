"""Backbones (DLinear-style linear, LSTM) and probabilistic heads (MSE, Gaussian, monotone quantiles)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DLinear(nn.Module):
    """Moving-average decomposition into trend and remainder, each mapped linearly to the horizon
    (Zeng et al. 2023), plus a linear map of the known-future covariates. Output: (B, H, D)."""

    def __init__(self, lookback: int, horizon: int, n_future: int, d: int = 16, kernel: int = 25):
        super().__init__()
        self.h, self.d, self.kernel = horizon, d, kernel
        self.trend = nn.Linear(lookback, horizon * d)
        self.season = nn.Linear(lookback, horizon * d)
        self.cov = nn.Linear(n_future, d)

    def forward(self, past, future):
        x = past[..., 0]  # (B, L)
        pad = (self.kernel - 1) // 2
        xp = F.pad(x.unsqueeze(1), (pad, self.kernel - 1 - pad), mode="replicate")
        trend = F.avg_pool1d(xp, self.kernel, stride=1).squeeze(1)
        out = self.trend(trend) + self.season(x - trend)
        return out.view(-1, self.h, self.d) + self.cov(future)


class LSTMNet(nn.Module):
    """LSTM encoder over the lookback; last hidden state mapped to per-horizon features."""

    def __init__(
        self,
        lookback: int,
        horizon: int,
        n_past: int,
        n_future: int,
        d: int = 16,
        hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.h, self.d = horizon, d
        self.lstm = nn.LSTM(n_past, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, horizon * d)
        self.cov = nn.Linear(n_future, d)
        self.mix = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))

    def forward(self, past, future):
        _, (h, _) = self.lstm(past)
        z = self.proj(h[-1]).view(-1, self.h, self.d) + self.cov(future)
        return self.mix(z)


class Head(nn.Module):
    """kind='mse' -> mean; 'gaussian' -> (mu, sigma); 'quantile' -> non-crossing quantiles."""

    def __init__(self, d: int, kind: str, n_levels: int = 13):
        super().__init__()
        self.kind = kind
        out = {"mse": 1, "gaussian": 2, "quantile": n_levels}[kind]
        self.lin = nn.Linear(d, out)
        self.mid = n_levels // 2

    def forward(self, feats):
        o = self.lin(feats)
        if self.kind == "mse":
            return o[..., 0]
        if self.kind == "gaussian":
            return o[..., 0], F.softplus(o[..., 1]) + 1e-3
        # Monotone by construction: median plus cumulative positive gaps outward.
        med = o[..., self.mid : self.mid + 1]
        down = torch.cumsum(F.softplus(o[..., : self.mid]).flip(-1), -1).flip(-1)
        up = torch.cumsum(F.softplus(o[..., self.mid + 1 :]), -1)
        return torch.cat([med - down, med, med + up], -1)
