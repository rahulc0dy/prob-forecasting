"""Naive and seasonal-naive forecasters: the bar every other model must clear.

Uncertainty comes from the empirical distribution of each method's own h-step errors on the log1p scale
over the last `resid_window` days of the training history (per series and horizon).
"""

from __future__ import annotations

import numpy as np

from forecast.core import LEVELS, Forecast, History
from forecast.models.base import Forecaster, empirical_quantiles


class SeasonalNaive(Forecaster):
    """y_hat(t+h) = y(t+h-period*ceil(h/period)). period=1 gives the naive forecast."""

    def __init__(self, horizon: int, period: int = 7, resid_window: int = 365):
        self.horizon = horizon
        self.period = period
        self.resid_window = resid_window
        self.name = "naive" if period == 1 else "seasonal_naive"

    def _source(self, t, h):
        return t + h - self.period * (-(-h // self.period))

    def fit(self, hist: History) -> SeasonalNaive:
        z = np.log1p(hist.y.values)  # T x S
        T, S = z.shape
        H = self.horizon
        self.rq = np.zeros((S, H, len(LEVELS)))
        self.eexp = np.zeros((S, H))
        start = max(T - self.resid_window - H, self.period * (-(-H // self.period)))
        for h in range(1, H + 1):
            t = np.arange(start, T - h)
            err = z[t + h] - z[self._source(t, h)]
            for j in range(S):
                self.rq[j, h - 1], self.eexp[j, h - 1] = empirical_quantiles(err[:, j])
        return self

    def predict(self, hist: History) -> Forecast:
        z = np.log1p(hist.y.values)
        T = len(z)
        src = np.array([self._source(T - 1, h) for h in range(1, self.horizon + 1)])
        zhat = z[src].T  # S x H
        fc = Forecast.from_log_quantiles(hist, zhat[..., None] + self.rq)
        fc.mean = np.maximum(np.exp(zhat) * self.eexp - 1, 0.0)
        return fc
