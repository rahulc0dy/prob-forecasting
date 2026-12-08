"""Linear-Gaussian state-space models from scratch.

Pure functions `kf_predict` and `kf_update` do one step each; `KalmanFilter` runs them over a series.
`LocalLevelSeasonal` is the baseline structural model used as a forecaster:

    z_t      = level_t + season_t + eps_t,             eps_t   ~ N(0, s2)
    level_t  = level_{t-1} + eta_t,                    eta_t   ~ N(0, q_level * s2)
    season_t = -(season_{t-1} + ... + season_{t-6}) + w_t,  w_t ~ N(0, q_season * s2)

The scale s2 is concentrated out of the likelihood, so the optimiser searches only two variance ratios.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from forecast.core import Forecast, History
from forecast.models.base import Forecaster

DIFFUSE = 1e7


def kf_predict(x: np.ndarray, P: np.ndarray, F: np.ndarray, Q: np.ndarray):
    """Time update: x <- F x, P <- F P F' + Q."""
    return F @ x, F @ P @ F.T + Q


def kf_update(x: np.ndarray, P: np.ndarray, y: float, Hrow: np.ndarray, R: float):
    """Measurement update for a scalar observation (Joseph form keeps P symmetric PSD).

    Returns (x, P, innovation v, innovation variance S). A NaN y skips the update.
    """
    if np.isnan(y):
        return x, P, np.nan, np.nan
    v = y - Hrow @ x
    PH = P @ Hrow
    S = Hrow @ PH + R
    K = PH / S
    IKH = np.eye(len(x)) - np.outer(K, Hrow)
    P = IKH @ P @ IKH.T + R * np.outer(K, K)
    return x + K * v, P, v, S


class KalmanFilter:
    def __init__(self, F, Q, Hrow, R):
        self.F, self.Q, self.Hrow, self.R = F, Q, Hrow, R

    def filter(self, z: np.ndarray, x0: np.ndarray, P0: np.ndarray):
        """Run predict/update over z. Returns filtered (x, P) at the end, innovations and variances."""
        x, P = x0, P0
        n = len(z)
        v = np.empty(n)
        S = np.empty(n)
        first = True
        for t in range(n):
            if not first:
                x, P = kf_predict(x, P, self.F, self.Q)
            first = False
            x, P, v[t], S[t] = kf_update(x, P, z[t], self.Hrow, self.R)
        return x, P, v, S

    def forecast(self, x, P, H: int):
        """Mean and variance of z_{t+1..t+H} given the filtered state at t."""
        mean, var = np.empty(H), np.empty(H)
        for h in range(H):
            x, P = kf_predict(x, P, self.F, self.Q)
            mean[h] = self.Hrow @ x
            var[h] = self.Hrow @ P @ self.Hrow + self.R
        return mean, var


def structural_matrices(period: int = 7):
    """F, Hrow for a random-walk level plus a dummy seasonal of the given period."""
    k = 1 + (period - 1)
    F = np.zeros((k, k))
    F[0, 0] = 1.0
    F[1, 1:] = -1.0
    F[2:, 1:-1] = np.eye(period - 2)
    Hrow = np.zeros(k)
    Hrow[0] = Hrow[1] = 1.0
    return F, Hrow


class LocalLevelSeasonal:
    def __init__(self, period: int = 7):
        self.period = period
        self.F, self.Hrow = structural_matrices(period)
        self.k = len(self.Hrow)

    def filter_for(self, q_level: float, q_season: float, s2: float = 1.0) -> KalmanFilter:
        Q = np.zeros((self.k, self.k))
        Q[0, 0] = q_level * s2
        Q[1, 1] = q_season * s2
        return KalmanFilter(self.F, Q, self.Hrow, s2)

    def initial(self, z0: float, s2: float = 1.0):
        x0 = np.zeros(self.k)
        x0[0] = z0
        return x0, np.eye(self.k) * DIFFUSE * s2

    def concentrated_loglik(self, log_q: np.ndarray, z: np.ndarray) -> tuple[float, float]:
        """Profile log-likelihood with s2 concentrated out. Returns (loglik, s2_hat)."""
        kf = self.filter_for(*np.exp(log_q), s2=1.0)
        x0, P0 = self.initial(z[0])
        _, _, v, S = kf.filter(z, x0, P0)
        d = self.k  # diffuse burn-in: skip the first k innovations
        v, S = v[d:], S[d:]
        ok = np.isfinite(v)
        v, S = v[ok], S[ok]
        n = len(v)
        s2 = float(np.mean(v**2 / S))
        ll = -0.5 * (n * np.log(2 * np.pi * s2) + np.sum(np.log(S)) + n)
        return ll, s2

    def fit(self, z: np.ndarray):
        """MLE of the variance ratios. Returns (q_level, q_season, s2)."""
        best = None
        for start in ([-4.0, -6.0], [-2.0, -8.0]):
            res = minimize(
                lambda p: -self.concentrated_loglik(p, z)[0],
                np.array(start),
                method="Nelder-Mead",
                options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 200},
            )
            if best is None or res.fun < best.fun:
                best = res
        _, s2 = self.concentrated_loglik(best.x, z)
        q = np.exp(best.x)
        return float(q[0]), float(q[1]), s2


class KalmanForecaster(Forecaster):
    """Per-series local level + weekly seasonal model on log1p(y).

    fit estimates the variances (MLE on the last fit_window days). predict keeps them fixed and filters
    through any new observations, continuing from a cached state when origins move forward.
    """

    name = "kalman"

    def __init__(self, horizon: int, fit_window: int = 730):
        self.horizon = horizon
        self.fit_window = fit_window
        self.ssm = LocalLevelSeasonal(7)

    def fit(self, hist: History) -> KalmanForecaster:
        z_all = np.log1p(hist.y.values[-self.fit_window :])
        self.start = hist.y.index[-len(z_all)]
        self.params = [self.ssm.fit(z_all[:, j]) for j in range(z_all.shape[1])]
        self.filters = [self.ssm.filter_for(ql, qs, s2) for ql, qs, s2 in self.params]
        self._cache: dict[int, tuple] = {}
        return self

    def _state(self, j: int, hist: History):
        y = hist.y.iloc[:, j].loc[self.start :]
        kf = self.filters[j]
        cached = self._cache.get(j)
        if cached is not None and cached[0] <= hist.origin and cached[0] >= y.index[0]:
            last, x, P = cached
            z_new = np.log1p(y.loc[last:].values[1:])
            for zt in z_new:
                x, P = kf_predict(x, P, kf.F, kf.Q)
                x, P, _, _ = kf_update(x, P, zt, kf.Hrow, kf.R)
        else:
            z = np.log1p(y.values)
            x, P, _, _ = kf.filter(z, *self.ssm.initial(z[0], kf.R))
        self._cache[j] = (hist.origin, x, P)
        return x, P

    def predict(self, hist: History) -> Forecast:
        loc, scale = [], []
        for j in range(len(self.params)):
            x, P = self._state(j, hist)
            m, v = self.filters[j].forecast(x, P, self.horizon)
            loc.append(m)
            scale.append(np.sqrt(v))
        return Forecast.from_log_normal(hist, np.array(loc), np.array(scale))
