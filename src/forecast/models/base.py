"""The one interface every forecaster implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from forecast.core import LEVELS, Forecast, History


class Forecaster(ABC):
    """fit(history) learns parameters; predict(history) forecasts the next history.horizon days.

    predict may read the whole history it is given (state-space models filter through new data),
    but it must not change learned parameters. Only fit does that.
    """

    name: str = "forecaster"

    @abstractmethod
    def fit(self, hist: History) -> Forecaster: ...

    @abstractmethod
    def predict(self, hist: History) -> Forecast: ...


def empirical_quantiles(resid: np.ndarray, levels=LEVELS) -> tuple[np.ndarray, float]:
    """Quantiles of residuals on the log scale, and E[exp(e)] for the back-transformed mean."""
    resid = resid[np.isfinite(resid)]
    if len(resid) < 10:
        raise ValueError("too few residuals for empirical quantiles")
    return np.quantile(resid, levels), float(np.mean(np.exp(resid)))
