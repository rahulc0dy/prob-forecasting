"""No forecast, feature, recalibration or policy decision may depend on data after its origin.

Each test perturbs every observation after a cut date and checks that everything at or before the cut
is bit-for-bit unchanged.
"""

import numpy as np
import pandas as pd
import pytest

from forecast.backtest.harness import run_backtest
from forecast.core import Panel
from forecast.data.splits import origins
from forecast.data.synthetic import SyntheticSpec, generate
from forecast.eval.metrics import seasonal_naive_scale
from forecast.features.lags import DirectFeatures
from forecast.models.baselines import SeasonalNaive
from forecast.models.deep.windows import make_windows
from forecast.models.ml.lgbm import LGBMForecaster
from forecast.policy.strategies import DriftPolicy, Scheduled
from forecast.probabilistic.conformal import ConformalRecalibrator
from forecast.statistics.ar import ARForecaster
from forecast.statistics.kalman import KalmanForecaster

H = 7
CUT = pd.Timestamp("2018-03-15")
SPEC = SyntheticSpec(n_series=4, start="2016-01-01", end="2018-06-30")


@pytest.fixture(scope="module")
def panels():
    panel, _ = generate(SPEC, seed=0)
    y = panel.y.copy()
    rng = np.random.default_rng(99)
    after = y.index > CUT
    y.loc[after] = rng.uniform(0, 1e5, size=y.loc[after].shape).round()
    return panel, Panel(panel.name, y, panel.holidays, promo=panel.promo)


def test_history_holds_nothing_after_origin(panels):
    panel, _ = panels
    hist = panel.history(CUT, H)
    assert hist.y.index[-1] == CUT
    assert hist.holidays.index[-1] == CUT + pd.Timedelta(days=H)


def test_direct_features_ignore_the_future(panels):
    clean, dirty = panels
    feats = DirectFeatures(H)
    a = feats.predict_rows(clean.history(CUT, H))
    b = feats.predict_rows(dirty.history(CUT, H))
    np.testing.assert_array_equal(a[0], b[0])
    ta = feats.train_rows(clean.history(CUT, H))
    tb = feats.train_rows(dirty.history(CUT, H))
    for x, z in zip(ta, tb):
        np.testing.assert_array_equal(x, z)


def test_deep_windows_ignore_the_future(panels):
    clean, dirty = panels
    for with_target in (True, False):
        a = make_windows(clean.history(CUT, H), 56, with_target=with_target)
        b = make_windows(dirty.history(CUT, H), 56, with_target=with_target)
        for x, z in zip(a, b):
            if x is not None:
                np.testing.assert_array_equal(x, z)


def _models():
    return [
        lambda: SeasonalNaive(H),
        lambda: ARForecaster(H, pmax=8),
        lambda: KalmanForecaster(H, fit_window=200),
        lambda: LGBMForecaster(H, "point", max_trees=30, holdout_days=30, n_threads=1),
    ]


@pytest.mark.parametrize("make", _models(), ids=["snaive", "ar", "kalman", "lgbm"])
def test_backtest_forecasts_before_cut_are_unchanged(panels, make):
    clean, dirty = panels
    orig = origins(CUT - pd.Timedelta(days=70), CUT + pd.Timedelta(days=30), H)
    scales = seasonal_naive_scale(clean.y, "2017-12-31")

    def run(panel):
        policy = DriftPolicy(
            scales,
            budget=3,
            mean_threshold=2.0,
            scale_threshold=2.0,
            frac=0.2,
            confirm=2,
            ratio_retrain=0.5,
            cooldown=7,
            error_ref=7,
            error_window=7,
        )
        cal = ConformalRecalibrator(panel.series, H, "aci", min_scores=5)
        return run_backtest(make(), panel, orig, H, strategy=policy, calibrator=cal)

    a, b = run(clean), run(dirty)
    before = a.records["origin"] <= CUT
    cols = [c for c in a.records.columns if c.startswith(("q", "rq", "mean"))]
    pd.testing.assert_frame_equal(a.records.loc[before, cols], b.records.loc[before, cols])
    acts_a = a.actions[a.actions["origin"] <= CUT] if len(a.actions) else a.actions
    acts_b = b.actions[b.actions["origin"] <= CUT] if len(b.actions) else b.actions
    pd.testing.assert_frame_equal(acts_a.reset_index(drop=True), acts_b.reset_index(drop=True))
    assert len(a.actions) > 1, "the policy should have acted, or this test checks nothing"


def test_scheduled_refits_use_only_past_data(panels):
    clean, dirty = panels
    orig = origins(CUT - pd.Timedelta(days=60), CUT + pd.Timedelta(days=20), H)
    a = run_backtest(ARForecaster(H, pmax=8), clean, orig, H, strategy=Scheduled(14))
    b = run_backtest(ARForecaster(H, pmax=8), dirty, orig, H, strategy=Scheduled(14))
    before = a.records["origin"] <= CUT
    np.testing.assert_array_equal(a.records.loc[before, "q0.5"], b.records.loc[before, "q0.5"])
    assert a.timing["n_fits"] >= 5
