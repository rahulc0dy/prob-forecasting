import numpy as np
import pandas as pd
import pytest

from forecast.backtest.harness import replay_recalibration, run_backtest
from forecast.data.splits import origins
from forecast.data.synthetic import SyntheticSpec, make_latent, sample_panel
from forecast.drift.injector import inject
from forecast.eval.metrics import seasonal_naive_scale
from forecast.policy.strategies import DriftPolicy, Oracle, Scheduled
from forecast.probabilistic.conformal import ConformalRecalibrator
from forecast.statistics.ar import ARForecaster

H = 7
SPEC = SyntheticSpec(
    n_series=5, start="2016-01-01", end="2018-12-31", holidays=False, promotions=False
)


def _panel(seed, drift=None):
    rng = np.random.default_rng(seed)
    latent = make_latent(SPEC, rng)
    if drift:
        latent, _ = inject(latent, [drift])
    return sample_panel(latent, rng)


def test_replayed_recalibration_equals_in_loop_recalibration():
    panel = _panel(0)
    orig = origins("2018-01-01", "2018-06-30", H)
    plain = run_backtest(ARForecaster(H, pmax=8), panel, orig, H)
    cal = ConformalRecalibrator(panel.series, H, "aci", min_scores=10)
    looped = run_backtest(ARForecaster(H, pmax=8), panel, orig, H, calibrator=cal)
    replayed = replay_recalibration(
        plain.records, ConformalRecalibrator(panel.series, H, "aci", min_scores=10), H
    )
    a = looped.records.sort_values(["origin", "series", "h"]).reset_index(drop=True)
    np.testing.assert_allclose(a["q0.05"], replayed["q0.05"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(a["q0.95"], replayed["q0.95"], rtol=1e-4, atol=1e-3)


def _policy_retrains(panel):
    orig = origins("2017-12-31", "2018-12-31", H)
    scales = seasonal_naive_scale(panel.y, "2017-12-31")
    res = run_backtest(
        ARForecaster(H, pmax=8),
        panel,
        orig,
        H,
        DriftPolicy(scales, budget=3),
        fit_window=365,
        halflife=60,
    )
    acts = res.actions
    return acts[acts["action"] == "retrain"]["origin"].iloc[1:]  # skip the initial fit


def test_policy_retrains_after_a_real_break_and_not_without_one():
    change = pd.Timestamp("2018-05-01")
    drifted = _policy_retrains(_panel(1, {"type": "abrupt", "start": change, "magnitude": -0.4}))
    assert len(drifted) >= 1
    assert drifted.min() >= change  # no retrain before the change
    assert (drifted.min() - change).days < 45
    assert len(_policy_retrains(_panel(1))) <= 1


def test_oracle_retrains_at_the_given_delays_within_budget():
    o = Oracle(["2020-01-10"], delays=[28, 91], budget=1)
    o.on_retrain(pd.Timestamp("2020-01-01"))
    days = pd.date_range("2020-01-02", "2020-06-30")
    fired = [d for d in days if o.decide(d, pd.DataFrame()) and (o.on_retrain(d) or True)]
    assert fired == [pd.Timestamp("2020-02-07")]  # second delay blocked by the budget


@pytest.mark.parametrize("every,expected", [(30, 6), (1000, 0)])
def test_scheduled_retrains(every, expected):
    s = Scheduled(every)
    s.on_retrain(pd.Timestamp("2020-01-01"))
    n = 0
    for d in pd.date_range("2020-01-02", "2020-06-30"):
        if s.decide(d, pd.DataFrame()):
            s.on_retrain(d)
            n += 1
    assert n == expected


def test_recalibrator_reset_returns_raw_forecasts():
    panel = _panel(2)
    orig = origins("2018-01-01", "2018-04-30", H)
    cal = ConformalRecalibrator(panel.series, H, "aci", min_scores=10)
    run_backtest(ARForecaster(H, pmax=8), panel, orig, H, calibrator=cal)
    hist = panel.history(pd.Timestamp("2018-05-01"), H)
    raw = ARForecaster(H, pmax=8).fit(hist).predict(hist)
    assert not np.allclose(cal.adjust(raw).q, raw.q)  # corrections are active
    cal.reset()
    np.testing.assert_allclose(cal.adjust(raw).q, raw.q, rtol=1e-12)


class _ResetLog(ConformalRecalibrator):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.resets = []

    def reset(self, since=None):
        self.resets.append(since)
        super().reset(since)


def test_reset_ignores_outcomes_of_the_replaced_model():
    """Forecasts issued before a retrain mature after it; their residuals must not refill the window."""
    panel = _panel(3)
    orig = origins("2018-01-01", "2018-06-30", H)
    cal = _ResetLog(panel.series, H, "aci", window=400, min_scores=10)
    run_backtest(
        ARForecaster(H, pmax=8),
        panel,
        orig,
        H,
        Scheduled(30),
        cal,
        reset_calibrator_on_retrain=True,
    )
    assert len(cal.resets) >= 3
    since, last = cal.resets[-1], orig[-1]
    assert since in orig
    for h in range(1, H + 1):
        expected = sum(1 for o in orig if since <= o and o + pd.Timedelta(days=h) <= last)
        assert (cal.n_seen[:, h - 1] == expected).all(), h
