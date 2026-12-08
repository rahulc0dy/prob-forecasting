"""Shared types: the data panel, the leak-proof History view, and the Forecast object.

Every model sees only a History, which is a copy of the panel truncated at the forecast origin.
Known-future covariates (holidays, planned promotions) extend to origin + horizon; nothing else does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

# Common quantile grid for every model: gives 95%, 90%, 80%, 60%, 40% and 20% central intervals.
LEVELS = np.array([0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975])
DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Panel:
    """A daily multi-series dataset.

    y: dates x series counts (float). Missing days are filled and flagged in `imputed`.
    holidays: bool Series over dates, extending past the end of y (calendar is known-future).
    promo: optional dates x series 0/1 frame of planned promotions (known-future).
    """

    name: str
    y: pd.DataFrame
    holidays: pd.Series
    imputed: pd.DataFrame | None = None
    promo: pd.DataFrame | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.y.index, pd.DatetimeIndex) or self.y.index.freq is None:
            raise ValueError("y needs a DatetimeIndex with daily freq (use asfreq('D'))")
        if self.y.index.freqstr != "D":
            raise ValueError(f"y must be daily, got {self.y.index.freqstr}")
        if self.y.isna().any().any():
            raise ValueError("y contains NaN: impute and flag missing days before building a Panel")

    @property
    def series(self) -> list[str]:
        return list(self.y.columns)

    @property
    def scored(self) -> pd.DataFrame:
        """True where a target is a real observation (imputed days are not scored)."""
        if self.imputed is None:
            return pd.DataFrame(True, index=self.y.index, columns=self.y.columns)
        return ~self.imputed

    def history(self, origin: pd.Timestamp, horizon: int, window: int | None = None) -> History:
        return History.from_panel(self, origin, horizon, window)


@dataclass(frozen=True)
class History:
    """Everything a model may see at a forecast origin. Built only by History.from_panel."""

    y: pd.DataFrame  # observations up to and including origin (a copy)
    origin: pd.Timestamp
    horizon: int
    holidays: pd.Series  # up to origin + horizon
    promo: pd.DataFrame | None  # up to origin + horizon
    weights_halflife: float | None = None  # recency weighting requested by the adaptation policy

    @classmethod
    def from_panel(
        cls, panel: Panel, origin, horizon: int, window: int | None = None, halflife=None
    ) -> History:
        origin = pd.Timestamp(origin)
        if origin not in panel.y.index:
            raise KeyError(f"origin {origin.date()} not in panel")
        end = origin + horizon * DAY
        start = panel.y.index[0] if window is None else origin - (window - 1) * DAY
        y = panel.y.loc[start:origin].copy()
        y.index.freq = "D"
        promo = None if panel.promo is None else panel.promo.loc[:end].copy()
        return cls(y, origin, horizon, panel.holidays.loc[:end].copy(), promo, halflife)

    @property
    def target_dates(self) -> pd.DatetimeIndex:
        return pd.date_range(self.origin + DAY, periods=self.horizon, freq="D")

    @property
    def series(self) -> list[str]:
        return list(self.y.columns)

    def recency_weights(self, n: int) -> np.ndarray:
        """Weights for the last n observations (oldest first); all ones without a halflife."""
        if not self.weights_halflife:
            return np.ones(n)
        age = np.arange(n)[::-1]
        return 0.5 ** (age / self.weights_halflife)


@dataclass
class Forecast:
    """Forecast for S series and H horizons at one origin, on the common quantile grid.

    q: (S, H, Q) quantiles on the original (count) scale, non-decreasing along Q.
    mean: (S, H) predictive mean on the original scale.
    loc, scale: optional Gaussian parameters on the log1p scale, for models with a density.
    """

    origin: pd.Timestamp
    series: list[str]
    dates: pd.DatetimeIndex
    q: np.ndarray
    mean: np.ndarray
    loc: np.ndarray | None = None
    scale: np.ndarray | None = None
    levels: np.ndarray = field(default_factory=lambda: LEVELS.copy())

    def __post_init__(self):
        s, h = len(self.series), len(self.dates)
        if self.q.shape != (s, h, len(self.levels)):
            raise ValueError(f"q has shape {self.q.shape}, expected {(s, h, len(self.levels))}")
        if self.mean.shape != (s, h):
            raise ValueError(f"mean has shape {self.mean.shape}, expected {(s, h)}")

    @classmethod
    def from_log_normal(cls, hist: History, loc: np.ndarray, scale: np.ndarray) -> Forecast:
        """Gaussian on the log1p scale; quantiles map back exactly because log1p is monotone."""
        scale = np.maximum(scale, 1e-6)
        z = stats.norm.ppf(LEVELS)
        q = np.expm1(loc[..., None] + scale[..., None] * z)
        mean = np.exp(loc + scale**2 / 2) - 1
        return cls(
            hist.origin,
            hist.series,
            hist.target_dates,
            np.maximum(q, 0.0),
            np.maximum(mean, 0.0),
            loc,
            scale,
        )

    @classmethod
    def from_log_quantiles(cls, hist: History, zq: np.ndarray) -> Forecast:
        """From quantiles on the log1p scale (S, H, Q). Sorts to remove crossing; mean by quadrature."""
        zq = np.sort(zq, axis=-1)
        q = np.maximum(np.expm1(zq), 0.0)
        return cls(hist.origin, hist.series, hist.target_dates, q, quantile_mean(q))

    def to_frame(self) -> pd.DataFrame:
        """Long format: one row per (series, target date)."""
        s, h = len(self.series), len(self.dates)
        out = pd.DataFrame(
            {
                "origin": self.origin,
                "series": np.repeat(self.series, h),
                "date": np.tile(self.dates, s),
                "h": np.tile(np.arange(1, h + 1), s),
                "mean": self.mean.ravel(),
            }
        )
        qcols = pd.DataFrame(self.q.reshape(s * h, -1), columns=qcol_names(self.levels))
        out = pd.concat([out, qcols], axis=1)
        if self.loc is not None:
            out["loc"] = self.loc.ravel()
            out["scale"] = self.scale.ravel()
        return out


def qcol_names(levels=LEVELS) -> list[str]:
    return [f"q{lv:g}" for lv in levels]


def quantile_mean(q: np.ndarray, levels=LEVELS) -> np.ndarray:
    """Approximate mean of a distribution known only through quantiles (trapezoid on the grid)."""
    edges = np.concatenate([[0.0], (levels[1:] + levels[:-1]) / 2, [1.0]])
    w = np.diff(edges)
    return (q * w).sum(-1)
