"""ETS (statsmodels) wrapped in the shared interface: additive error, damped additive trend, weekly
additive season, on log1p(y). Parameters are fixed between fits; predict re-smooths with them."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from forecast.core import Forecast, History
from forecast.models.base import Forecaster


def _model(z: pd.Series) -> ETSModel:
    return ETSModel(
        z, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
    )


class ETSForecaster(Forecaster):
    name = "ets"

    def __init__(self, horizon: int, fit_window: int = 1095):
        self.horizon = horizon
        self.fit_window = fit_window

    def fit(self, hist: History) -> ETSForecaster:
        z = np.log1p(hist.y.iloc[-self.fit_window :])
        self.start = z.index[0]
        self.params = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for col in z.columns:
                self.params.append(_model(z[col]).fit(disp=False, maxiter=200).params)
        return self

    def predict(self, hist: History) -> Forecast:
        z = np.log1p(hist.y.loc[self.start :])
        n = len(z)
        loc, scale = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for col, params in zip(z.columns, self.params):
                res = _model(z[col]).smooth(params)
                pred = res.get_prediction(start=n, end=n + self.horizon - 1)
                loc.append(np.asarray(pred.predicted_mean))
                scale.append(np.sqrt(np.asarray(pred.forecast_variance)))
        return Forecast.from_log_normal(hist, np.array(loc), np.array(scale))
