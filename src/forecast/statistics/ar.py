"""AR(p) from scratch: least squares, AIC/BIC order selection, recursive multi-step Gaussian forecasts.

z_t = c + phi_1 z_{t-1} + ... + phi_p z_{t-p} + e_t,   e_t ~ N(0, sigma^2)
h-step forecast variance = sigma^2 * sum_{j<h} psi_j^2, with psi the MA(infinity) weights.
"""

from __future__ import annotations

import numpy as np

from forecast.core import Forecast, History
from forecast.models.base import Forecaster


def lag_matrix(z: np.ndarray, p: int, start: int | None = None):
    """Design [1, z_{t-1}, ..., z_{t-p}] and target z_t for t = start..n-1 (start >= p)."""
    start = p if start is None else start
    n = len(z)
    t = np.arange(start, n)
    X = np.column_stack([np.ones(len(t))] + [z[t - k] for k in range(1, p + 1)])
    return X, z[t]


def fit_ols(z: np.ndarray, p: int, start: int | None = None, weights: np.ndarray | None = None):
    """(Weighted) least squares. Returns (coef [c, phi_1..phi_p], sigma2, n_obs).

    weights apply to the targets z[start:]; sigma2 is the weighted mean squared residual.
    """
    X, y = lag_matrix(z, p, start)
    w = np.ones(len(y)) if weights is None else weights[-len(y) :]
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    resid = y - X @ coef
    sigma2 = float(np.sum(w * resid**2) / np.sum(w))
    return coef, sigma2, len(y)


def select_order(z: np.ndarray, pmax: int, criterion: str = "aic") -> int:
    """Pick p in 1..pmax on a common sample (all fits start at pmax so the criteria are comparable)."""
    best, best_p = np.inf, 1
    for p in range(1, pmax + 1):
        _, sigma2, n = fit_ols(z, p, start=pmax)
        k = p + 1
        penalty = 2 * k if criterion == "aic" else k * np.log(n)
        ic = n * np.log(sigma2) + penalty
        if ic < best:
            best, best_p = ic, p
    return best_p


def psi_weights(phi: np.ndarray, H: int) -> np.ndarray:
    """MA(infinity) weights psi_0..psi_{H-1} of an AR polynomial."""
    psi = np.zeros(H)
    psi[0] = 1.0
    for j in range(1, H):
        k = min(j, len(phi))
        psi[j] = phi[:k] @ psi[j - 1 :: -1][:k]
    return psi


def ar_forecast(z: np.ndarray, coef: np.ndarray, sigma2: float, H: int):
    """Recursive mean and variance for horizons 1..H from the end of z."""
    c, phi = coef[0], coef[1:]
    p = len(phi)
    buf = list(z[-p:]) if p else []
    mean = np.zeros(H)
    for h in range(H):
        nxt = c + sum(phi[k] * buf[-1 - k] for k in range(p))
        mean[h] = nxt
        buf.append(nxt)
    var = sigma2 * np.cumsum(psi_weights(phi, H) ** 2)
    return mean, var


class ARForecaster(Forecaster):
    """Per-series AR(p) on log1p(y); order chosen by an information criterion at each fit."""

    name = "ar"

    def __init__(
        self, horizon: int, pmax: int = 21, criterion: str = "aic", fit_window: int | None = 1095
    ):
        self.horizon = horizon
        self.pmax = pmax
        self.criterion = criterion
        self.fit_window = fit_window

    def fit(self, hist: History) -> ARForecaster:
        z_all = np.log1p(hist.y.values)
        if self.fit_window:
            z_all = z_all[-self.fit_window :]
        w = hist.recency_weights(len(z_all))
        self.params = []
        for j in range(z_all.shape[1]):
            z = z_all[:, j]
            p = select_order(z, self.pmax, self.criterion)
            coef, sigma2, _ = fit_ols(z, p, weights=w)
            self.params.append((coef, sigma2))
        return self

    def predict(self, hist: History) -> Forecast:
        z_all = np.log1p(hist.y.values)
        loc, scale = [], []
        for j, (coef, sigma2) in enumerate(self.params):
            m, v = ar_forecast(z_all[:, j], coef, sigma2, self.horizon)
            loc.append(m)
            scale.append(np.sqrt(v))
        return Forecast.from_log_normal(hist, np.array(loc), np.array(scale))
