"""Config loading, dataset construction, regime labels and the model registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from forecast.core import Panel
from forecast.data.splits import Splits
from forecast.models.base import Forecaster


def load_config(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_path"] = str(path)
    return cfg


def load_dataset(cfg: dict) -> tuple[Panel, Splits]:
    d = cfg["dataset"]
    if d["name"] == "synthetic":
        from forecast.data.synthetic import SyntheticSpec, generate

        panel, labels = generate(
            SyntheticSpec(**d.get("spec", {})), seed=d.get("seed", 0), drifts=d.get("drifts", [])
        )
        panel.meta["drifts"] = d.get("drifts", [])
        panel.meta["labels"] = labels
    elif d["name"] == "melbourne":
        from forecast.data import melbourne

        panel = melbourne.load(start=d["start"], end=d["end"], min_coverage=d["min_coverage"])
    else:
        raise ValueError(d["name"])
    return panel, Splits.from_dict(cfg["splits"])


def regimes(panel: Panel, records: pd.DataFrame) -> np.ndarray:
    """Regime label per record: exact drift labels (synthetic) or lockdown windows (Melbourne)."""
    dates = pd.to_datetime(records["date"])
    if panel.name == "melbourne":
        lock = np.zeros(len(records), bool)
        for a, b in panel.meta["lockdowns"]:
            lock |= (dates >= a) & (dates <= b)
        return np.where(lock, "lockdown", np.where(dates < "2020-03-01", "pre_covid", "covid_open"))
    out = np.full(len(records), "stable", dtype=object)
    for d in panel.meta.get("drifts", []):
        hit = records["series"].isin(d["series"] or panel.series).to_numpy() & (dates >= d["start"])
        out[hit] = "drift"
    return out


def make_model(spec: dict, horizon: int, seed: int = 0, tuned: dict | None = None) -> Forecaster:
    kind = spec["kind"]
    params = dict((tuned or {}).get(spec.get("tune"), {}))
    params.update(spec.get("params", {}))
    if kind in ("naive", "seasonal_naive"):
        from forecast.models.baselines import SeasonalNaive

        return SeasonalNaive(horizon, period=1 if kind == "naive" else 7)
    if kind == "ar":
        from forecast.statistics.ar import ARForecaster

        return ARForecaster(horizon, **params)
    if kind == "kalman":
        from forecast.statistics.kalman import KalmanForecaster

        return KalmanForecaster(horizon, **{"fit_window": 365, **params})
    if kind == "ets":
        from forecast.statistics.ets import ETSForecaster

        return ETSForecaster(horizon, **params)
    if kind == "lgbm":
        from forecast.models.ml.lgbm import LGBMForecaster

        return LGBMForecaster(horizon, spec["mode"], params=params, seed=seed)
    if kind == "deep":
        from forecast.models.deep.forecaster import DeepForecaster

        return DeepForecaster(horizon, spec["arch"], spec["head"], seed=seed, **params)
    raise ValueError(kind)


def is_learned(spec: dict) -> bool:
    return spec["kind"] in ("lgbm", "deep")
