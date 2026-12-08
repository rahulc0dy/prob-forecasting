"""Point, probabilistic and calibration metrics on forecast records.

A record frame has one row per (origin, series, target date) with columns
y, mean, q<level>..., and optionally loc/scale (Gaussian on log1p) for models with a density.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from forecast.core import LEVELS, qcol_names

INTERVALS = (0.8, 0.9, 0.95)


def _grid_weights(levels=LEVELS) -> np.ndarray:
    edges = np.concatenate([[0.0], (levels[1:] + levels[:-1]) / 2, [1.0]])
    return np.diff(edges)


def pinball(y: np.ndarray, q: np.ndarray, levels=LEVELS) -> np.ndarray:
    """Pinball loss per row and level. y: (n,), q: (n, Q) -> (n, Q)."""
    diff = y[:, None] - q
    return np.maximum(levels * diff, (levels - 1) * diff)


def crps_from_quantiles(y: np.ndarray, q: np.ndarray, levels=LEVELS) -> np.ndarray:
    """CRPS = 2 * integral over tau of the pinball loss, approximated on the level grid.

    The same approximation is applied to every model, so CRPS comparisons are fair even though the
    absolute value differs slightly from the exact CRPS of a parametric forecast.
    """
    return 2 * (pinball(y, q, levels) * _grid_weights(levels)).sum(1)


def crps_gaussian(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact CRPS of N(mu, sigma^2) at x (used in tests to check the quantile approximation)."""
    w = (x - mu) / sigma
    return sigma * (w * (2 * stats.norm.cdf(w) - 1) + 2 * stats.norm.pdf(w) - 1 / np.sqrt(np.pi))


def log1p_normal_nll(y, loc, scale) -> np.ndarray:
    """-log density of Y on the count scale when log1p(Y) ~ N(loc, scale^2)."""
    z = np.log1p(y)
    return -stats.norm.logpdf(z, loc, scale) + z  # Jacobian: d log1p(y)/dy = 1/(1+y)


def pit_values(y, q, loc=None, scale=None, levels=LEVELS) -> np.ndarray:
    """Probability integral transform F(y). Exact with a density, else interpolated on the grid."""
    if loc is not None:
        return stats.norm.cdf(np.log1p(y), loc, scale)
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    nq = len(levels)
    k = (q <= y[:, None]).sum(1)  # how many quantiles lie at or below y
    out = np.where(k == 0, levels[0] / 2, (1 + levels[-1]) / 2)
    mid = (k > 0) & (k < nq)
    rows = np.flatnonzero(mid)
    lo_i, hi_i = k[mid] - 1, k[mid]
    q_lo, q_hi = q[rows, lo_i], q[rows, hi_i]
    width = q_hi - q_lo
    frac = np.where(width > 0, (y[rows] - q_lo) / np.where(width > 0, width, 1), 0.5)
    out[rows] = levels[lo_i] + frac * (levels[hi_i] - levels[lo_i])
    return out


def interval_index(coverage: float, levels=LEVELS) -> tuple[int, int]:
    a = (1 - coverage) / 2
    lo = int(np.argmin(np.abs(levels - a)))
    hi = int(np.argmin(np.abs(levels - (1 - a))))
    if not (np.isclose(levels[lo], a) and np.isclose(levels[hi], 1 - a)):
        raise ValueError(f"{coverage} interval not on the level grid")
    return lo, hi


def seasonal_naive_scale(y: pd.DataFrame, end, period: int = 7) -> pd.Series:
    """MASE denominator per series: in-sample mean |y_t - y_{t-period}| up to `end`."""
    yy = y.loc[:end]
    return (yy - yy.shift(period)).abs().mean()


def score(records: pd.DataFrame, scales: pd.Series, levels=LEVELS) -> pd.DataFrame:
    """Add per-row metrics to a record frame (rows without an observed y are dropped)."""
    r = records.dropna(subset=["y"]).copy()
    if "scored" in r:
        r = r[r["scored"]].copy()
    y = r["y"].to_numpy(float)
    q = r[qcol_names(levels)].to_numpy(float)
    med = q[:, int(np.argmin(np.abs(levels - 0.5)))]
    sc = r["series"].map(scales).to_numpy(float)
    has_density = "loc" in r and r["loc"].notna().all()
    loc = r["loc"].to_numpy(float) if has_density else None
    scale = r["scale"].to_numpy(float) if has_density else None

    r["ae"] = np.abs(y - med)
    r["se"] = (y - r["mean"].to_numpy(float)) ** 2
    denom = np.abs(y) + np.abs(med)
    r["smape"] = np.where(denom > 0, 2 * r["ae"] / np.where(denom > 0, denom, 1), 0.0)
    r["sae"] = r["ae"] / sc
    r["crps"] = crps_from_quantiles(y, q, levels)
    r["scrps"] = r["crps"] / sc
    r["pit"] = pit_values(y, q, loc, scale, levels)
    r["nll"] = log1p_normal_nll(y, loc, scale) if has_density else np.nan
    for c in INTERVALS:
        lo, hi = interval_index(c, levels)
        r[f"cov{int(c * 100)}"] = ((y >= q[:, lo]) & (y <= q[:, hi])).astype(float)
        r[f"width{int(c * 100)}"] = (q[:, hi] - q[:, lo]) / sc
    return r


def summarize(scored: pd.DataFrame, by=("h",)) -> pd.DataFrame:
    """Aggregate scored rows. RMSE is per group; MASE = mean scaled AE; scaled CRPS likewise."""
    g = scored.groupby(list(by)) if by else scored.assign(_all=0).groupby("_all")
    out = pd.DataFrame(
        {
            "mae": g["ae"].mean(),
            "rmse": np.sqrt(g["se"].mean()),
            "mase": g["sae"].mean(),
            "smape": g["smape"].mean(),
            "crps": g["crps"].mean(),
            "scrps": g["scrps"].mean(),
            "nll": g["nll"].mean(),
            **{f"cov{int(c * 100)}": g[f"cov{int(c * 100)}"].mean() for c in INTERVALS},
            **{f"width{int(c * 100)}": g[f"width{int(c * 100)}"].mean() for c in INTERVALS},
            "n": g.size(),
        }
    )
    return out


def pit_histogram(pit: np.ndarray, bins: int = 10) -> np.ndarray:
    """Relative frequency per PIT bin divided by the uniform frequency (1 everywhere = calibrated)."""
    counts, _ = np.histogram(np.clip(pit, 0, 1), bins=bins, range=(0, 1))
    return counts / counts.sum() * bins


def crossing_rate(q: np.ndarray) -> float:
    """Fraction of forecasts whose raw quantiles cross (any decrease along the level axis)."""
    return float(np.mean((np.diff(q, axis=-1) < -1e-9).any(-1)))
