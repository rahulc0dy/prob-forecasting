"""Direct-strategy design matrix: one row per (series, origin t, horizon h).

Everything is on z = log1p(y) and relative to the series' trailing 28-day mean level at the origin.
This per-window normalisation makes one global model work across series of very different size.
    target    z[t+h] - level[t]
    lags      z[t-k] - level[t],              k = 0..n_lags-1
    seasonal  z[t+h-7m] - level[t],           the m most recent same-weekday values at or before t
    rolling   7-day mean - level, 28-day sd, at t
    calendar  of the target date (known-future), promotion at the target date (known-future)
    h, series code
Only values at positions <= t are read, so building from a History cannot see past the origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast.core import History
from forecast.features.calendar import calendar_features


class DirectFeatures:
    def __init__(
        self, horizon: int, n_lags: int = 14, seasonal_weeks: int = 4, level_window: int = 28
    ):
        self.horizon = horizon
        self.n_lags = n_lags
        self.seasonal_weeks = seasonal_weeks
        self.level_window = level_window
        self.min_history = max(n_lags, 7 * (seasonal_weeks + 2), level_window)
        self.names: list[str] = []

    def _series_arrays(self, z: np.ndarray):
        s = pd.Series(z)
        level = s.rolling(self.level_window, min_periods=7).mean().values
        m7 = s.rolling(7, min_periods=3).mean().values
        sd28 = s.rolling(28, min_periods=7).std().fillna(0.0).values
        return level, m7, sd28

    def _rows(self, z, level, m7, sd28, t, h, cal, promo_col, code):
        base = level[t][:, None]
        lags = z[t[:, None] - np.arange(self.n_lags)] - base
        m0 = -(-h // 7)  # ceil(h / 7): most recent same weekday at or before the origin
        seas = z[t[:, None] + h - 7 * np.arange(m0, m0 + self.seasonal_weeks)] - base
        cols = [
            lags,
            seas,
            (m7[t] - level[t])[:, None],
            sd28[t][:, None],
            cal[t + h],
            np.full((len(t), 1), h),
            np.full((len(t), 1), code),
        ]
        if promo_col is not None:
            cols.insert(-2, promo_col[t + h][:, None])
        return np.hstack(cols)

    def _setup(self, hist: History):
        dates = hist.y.index.append(hist.target_dates)
        cal = calendar_features(dates, hist.holidays)
        names = (
            [f"lag{k}" for k in range(self.n_lags)]
            + [f"slag{m}" for m in range(self.seasonal_weeks)]
            + ["m7_rel", "sd28"]
            + list(cal.columns)
        )
        if hist.promo is not None:
            names.append("promo")
        self.names = names + ["h", "series"]
        promo = None if hist.promo is None else hist.promo.reindex(dates).fillna(0.0)
        return cal.values.astype(float), promo

    def train_rows(self, hist: History, stride: int = 1):
        """Training rows whose targets are observed (t + h <= last history day).

        Returns X, target, recency weight, and the target's position in hist.y (for temporal holdouts).
        """
        cal, promo = self._setup(hist)
        X, Y, W, P = [], [], [], []
        T = len(hist.y)
        weights = hist.recency_weights(T)
        for code, col in enumerate(hist.series):
            z = np.log1p(hist.y[col].values)
            level, m7, sd28 = self._series_arrays(z)
            pcol = None if promo is None else promo[col].values
            for h in range(1, self.horizon + 1):
                t = np.arange(self.min_history, T - h, stride)
                if len(t) == 0:
                    continue
                X.append(self._rows(z, level, m7, sd28, t, h, cal, pcol, code))
                Y.append(z[t + h] - level[t])
                W.append(weights[t + h])
                P.append(t + h)
        return np.vstack(X), np.concatenate(Y), np.concatenate(W), np.concatenate(P)

    def predict_rows(self, hist: History):
        """Rows for the origin, ordered series-major then horizon. Also returns the level per series."""
        cal, promo = self._setup(hist)
        T = len(hist.y)
        t = np.array([T - 1])
        X, levels = [], []
        for code, col in enumerate(hist.series):
            z = np.log1p(hist.y[col].values)
            level, m7, sd28 = self._series_arrays(z)
            pcol = None if promo is None else promo[col].values
            for h in range(1, self.horizon + 1):
                X.append(self._rows(z, level, m7, sd28, t, h, cal, pcol, code))
            levels.append(level[-1])
        return np.vstack(X), np.array(levels)
