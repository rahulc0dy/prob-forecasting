"""Conformal recalibration of the quantile grid, adapted for drift with Adaptive Conformal Inference.

Each quantile level tau is recalibrated on its own (one-sided), per series and horizon, on the log1p
scale. The score of a matured outcome is the signed residual from the raw quantile:
    s = log1p(y) - log1p(q_tau)
and the issued quantile is log1p(q_tau) + Quantile_{a_tau}(recent scores).

Recalibrating quantiles one-sided, rather than widening central intervals symmetrically (CQR), matters
under drift: a level shift moves all scores together, so every quantile shifts with it. Symmetric widening
can only restore coverage by inflating every interval, which ruins CRPS. An earlier version did that, and
the benchmark showed it.

mode="aci"   a_tau moves after every matured outcome (Gibbs & Candes 2021, applied per level):
             a <- a + gamma * (tau - 1{y <= issued q_tau}); corrections are recomputed every origin.
mode="split" a_tau = tau; corrections recomputed only when refresh() is called (the policy's
             "recalibrate" action) from the last `window` scores.

Scores are winsorized at Tukey fences (quartiles -/+ `fence` IQR of the current window) once the window
holds `min_scores` values. One-off calendar outliers (a closure day copied by a seasonal-naive forecast,
say) would otherwise sit in the window for `window` days and inflate the extreme quantiles, while a real
level shift (tenths of a log unit) passes through. Set fence=None to disable.

Only matured outcomes (target date <= current origin) are ever passed to update().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast.core import LEVELS, Forecast, qcol_names


class ConformalRecalibrator:
    def __init__(
        self,
        series: list[str],
        horizon: int,
        mode: str = "aci",
        gamma: float = 0.01,
        window: int = 120,
        min_scores: int = 20,
        fence: float | None = 3.0,
        levels=LEVELS,
    ):
        if mode not in ("aci", "split"):
            raise ValueError(mode)
        self.mode, self.gamma, self.window, self.min_scores = mode, gamma, window, min_scores
        self.fence = fence
        self.levels = np.asarray(levels)
        self.sidx = {s: i for i, s in enumerate(series)}
        S, Q = len(series), len(levels)
        self.scores = np.full((S, horizon, Q, window), np.nan)
        self.n_seen = np.zeros((S, horizon), dtype=int)
        self.a = np.broadcast_to(self.levels, (S, horizon, Q)).copy()
        self.correction = np.zeros((S, horizon, Q))
        self.n_refresh = 0
        self.since = None

    def reset(self, since=None) -> None:
        """Forget all scores and adaptive levels. Call when the model being calibrated is replaced:
        residuals of the old model say nothing about the new one, and keeping them made
        retrain + ACI worse than ACI alone in every synthetic replicate.

        ``since`` is the origin of the first forecast from the new model. Forecasts the old model
        issued before it keep maturing for up to ``horizon`` days after the reset; their outcomes
        are ignored, or they would refill the window with exactly the residuals the reset removed.
        """
        self.since = None if since is None else pd.Timestamp(since)
        self.scores[:] = np.nan
        self.n_seen[:] = 0
        self.a[:] = self.levels
        self.correction[:] = 0.0

    def _compute(self, a: np.ndarray) -> np.ndarray:
        """Empirical a-quantile of the recent scores, per (series, horizon, level)."""
        n = np.sum(np.isfinite(self.scores), -1)
        c = _order_quantile(np.sort(self.scores, -1), n, a)
        return np.where(n < self.min_scores, 0.0, np.nan_to_num(c))

    def refresh(self) -> None:
        """Recompute corrections from the recent scores (the 'recalibrate' action)."""
        target = np.broadcast_to(self.levels, self.a.shape) if self.mode == "split" else self.a
        self.correction = self._compute(target)
        self.n_refresh += 1

    def adjust(self, fc: Forecast) -> Forecast:
        if self.mode == "aci":
            self.correction = self._compute(self.a)
        rows = [self.sidx[s] for s in fc.series]
        c = self.correction[rows, : len(fc.dates)]
        zq = np.sort(np.log1p(fc.q) + c, -1)
        q = np.maximum(np.expm1(zq), 0.0)
        return Forecast(fc.origin, fc.series, fc.dates, q, fc.mean, None, None, fc.levels)

    def update(self, matured: pd.DataFrame) -> None:
        """matured: rows with series, h, y, raw quantiles r<q...> and issued quantiles q<...>."""
        if matured.empty:
            return
        if self.since is not None:
            matured = matured[pd.to_datetime(matured["origin"]) >= self.since]
            if matured.empty:
                return
        if "scored" in matured:
            matured = matured[matured["scored"].astype(bool)]  # imputed outcomes teach nothing
            if matured.empty:
                return
        rank = matured.groupby(["series", "h"]).cumcount().to_numpy()
        if rank.max() > 0:  # several outcomes for one (series, h): apply them in order
            for k in range(rank.max() + 1):
                self.update(matured[rank == k])
            return
        names = qcol_names(self.levels)
        y = matured["y"].to_numpy(float)
        z = np.log1p(y)
        raw = np.log1p(matured[["r" + n for n in names]].to_numpy(float))
        issued = matured[names].to_numpy(float)
        si = matured["series"].map(self.sidx).to_numpy()
        hi_ = matured["h"].to_numpy() - 1
        pos = self.n_seen[si, hi_] % self.window
        new = z[:, None] - raw  # rows x Q
        if self.fence is not None:
            buf = self.scores[si, hi_]  # rows x Q x W
            enough = np.sum(np.isfinite(buf), -1) >= self.min_scores
            if enough.any():
                srt = np.sort(buf, -1)
                n = np.sum(np.isfinite(buf), -1)
                q1 = _order_quantile(srt, n, np.full(n.shape, 0.25))
                q3 = _order_quantile(srt, n, np.full(n.shape, 0.75))
                iqr = q3 - q1
                clipped = np.clip(new, q1 - self.fence * iqr, q3 + self.fence * iqr)
                new = np.where(enough, clipped, new)
        self.scores[si, hi_, :, pos] = new
        if self.mode == "aci":
            below = (y[:, None] <= issued).astype(float)
            self.a[si, hi_] += self.gamma * (self.levels[None] - below)
        self.n_seen[si, hi_] += 1


def _order_quantile(srt: np.ndarray, n: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Linear-interpolated a-quantile along the last axis of `srt` (sorted, NaN last, n finite)."""
    pos = np.clip(a, 0, 1) * np.maximum(n - 1, 0)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    v_lo = np.take_along_axis(srt, lo[..., None], -1)[..., 0]
    v_hi = np.take_along_axis(srt, hi[..., None], -1)[..., 0]
    return v_lo + (pos - lo) * (v_hi - v_lo)
