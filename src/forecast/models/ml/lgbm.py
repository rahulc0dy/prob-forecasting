"""Global LightGBM forecaster, direct strategy with horizon as a feature.

Two probabilistic heads (the plan's "point vs quantile training" ablation):
    point     L2 on the level-normalised log target; quantiles from the empirical distribution of
              holdout residuals per horizon (split-conformal style, pooled across series).
    quantile  one model per level on the pinball loss; crossings counted, then removed by sorting.

The last `holdout_days` of the training history are a temporal holdout for early stopping (and for the
residuals in point mode). The final model is refit on all the history with the chosen number of trees.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from forecast.core import LEVELS, Forecast, History
from forecast.features.lags import DirectFeatures
from forecast.models.base import Forecaster, empirical_quantiles

DEFAULT_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
)


class LGBMForecaster(Forecaster):
    def __init__(
        self,
        horizon: int,
        mode: str = "point",
        params: dict | None = None,
        max_trees: int = 1000,
        holdout_days: int = 91,
        train_window: int | None = 1095,
        stride: int = 1,
        seed: int = 0,
        n_threads: int = 0,
    ):
        if mode not in ("point", "quantile"):
            raise ValueError(mode)
        self.horizon = horizon
        self.mode = mode
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.max_trees = max_trees
        self.holdout_days = holdout_days
        self.train_window = train_window
        self.stride = stride
        self.seed = seed
        self.n_threads = n_threads
        self.feats = DirectFeatures(horizon)
        self.name = f"lgbm_{mode}"
        self.crossings: list[float] = []

    def _base(self, objective: str, alpha: float | None = None) -> dict:
        p = {
            **self.params,
            "objective": objective,
            "seed": self.seed,
            "verbose": -1,
            "num_threads": self.n_threads,
            "deterministic": True,
        }
        if alpha is not None:
            p["alpha"] = alpha
        return p

    def _dataset(self, X, y, w, ref=None):
        cat = [self.feats.names.index("series")]
        return lgb.Dataset(
            X, y, weight=w, categorical_feature=cat, free_raw_data=False, reference=ref
        )

    def fit(self, hist: History) -> LGBMForecaster:
        if self.train_window and len(hist.y) > self.train_window:
            hist = History(
                hist.y.iloc[-self.train_window :],
                hist.origin,
                hist.horizon,
                hist.holidays,
                hist.promo,
                hist.weights_halflife,
            )
        X, y, w, pos = self.feats.train_rows(hist, stride=self.stride)
        hold = pos >= len(hist.y) - self.holdout_days
        h_col = X[:, self.feats.names.index("h")].astype(int)

        dtr = self._dataset(X[~hold], y[~hold], w[~hold])
        dho = self._dataset(X[hold], y[hold], w[hold], ref=dtr)
        probe = lgb.train(
            self._base("l2"),
            dtr,
            self.max_trees,
            valid_sets=[dho],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        self.n_trees = max(probe.best_iteration, 20)
        full = self._dataset(X, y, w)

        if self.mode == "point":
            resid = y[hold] - probe.predict(X[hold], num_iteration=self.n_trees)
            hh = h_col[hold]
            self.rq = np.zeros((self.horizon, len(LEVELS)))
            self.eexp = np.zeros(self.horizon)
            for h in range(1, self.horizon + 1):
                self.rq[h - 1], self.eexp[h - 1] = empirical_quantiles(resid[hh == h])
            self.models = [lgb.train(self._base("l2"), full, self.n_trees)]
        else:
            self.models = [lgb.train(self._base("quantile", a), full, self.n_trees) for a in LEVELS]
        return self

    def predict(self, hist: History) -> Forecast:
        X, level = self.feats.predict_rows(hist)
        S, H = len(hist.series), self.horizon
        if self.mode == "point":
            pred = self.models[0].predict(X).reshape(S, H) + level[:, None]
            fc = Forecast.from_log_quantiles(hist, pred[..., None] + self.rq[None])
            fc.mean = np.maximum(np.exp(pred) * self.eexp[None] - 1, 0.0)
            return fc
        zq = np.stack([m.predict(X) for m in self.models], -1).reshape(S, H, -1)
        zq = zq + level[:, None, None]
        self.crossings.append(float(np.mean((np.diff(zq, axis=-1) < 0).any(-1))))
        return Forecast.from_log_quantiles(hist, zq)
