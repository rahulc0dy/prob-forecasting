import numpy as np
import pandas as pd
import pytest

from forecast.core import LEVELS, Forecast, History
from forecast.data.splits import Splits, TestLock, origins
from forecast.data.synthetic import SyntheticSpec, make_latent
from forecast.drift.detectors import (
    CUSUM,
    EWMA,
    PageHinkley,
    RollingKSUniform,
    ScaleCUSUM,
    psi,
    run_alarms,
)
from forecast.drift.injector import inject
from forecast.probabilistic.conformal import ConformalRecalibrator


def test_injector_abrupt_shift_is_exact():
    rng = np.random.default_rng(0)
    lat = make_latent(SyntheticSpec(n_series=3, end="2017-12-31"), rng)
    out, labels = inject(lat, [{"type": "abrupt", "start": "2017-06-01", "magnitude": -0.3}])
    diff = np.exp(out.logmu - lat.logmu)
    assert np.allclose(diff.loc[:"2017-05-31"], 1.0)
    assert np.allclose(diff.loc["2017-06-01":], 0.7)
    assert labels.loc[0, "type"] == "abrupt"


@pytest.mark.parametrize(
    "drift",
    [
        {"type": "gradual", "start": "2017-06-01", "magnitude": -0.3, "duration": 30},
        {"type": "seasonal", "start": "2017-06-01", "weekend": 0.2},
        {
            "type": "recurring",
            "start": "2017-06-01",
            "magnitude": 0.3,
            "on": 7,
            "off": 7,
            "cycles": 3,
        },
        {"type": "phase", "start": "2017-06-01", "shift": 2},
    ],
)
def test_injector_leaves_pre_change_data_untouched(drift):
    rng = np.random.default_rng(0)
    lat = make_latent(SyntheticSpec(n_series=2, end="2017-12-31"), rng)
    out, labels = inject(lat, [drift])
    assert np.allclose(out.logmu.loc[:"2017-05-31"], lat.logmu.loc[:"2017-05-31"])
    assert not np.allclose(out.logmu.loc["2017-06-01":], lat.logmu.loc["2017-06-01":])
    if drift["type"] == "gradual":
        full = out.logmu.loc["2017-07-15":] - lat.logmu.loc["2017-07-15":]
        assert np.allclose(full, np.log(0.7))


def test_injector_variance_changes_only_dispersion():
    rng = np.random.default_rng(0)
    lat = make_latent(SyntheticSpec(n_series=2, end="2017-12-31"), rng)
    out, _ = inject(lat, [{"type": "variance", "start": "2017-06-01", "factor": 2.0}])
    assert np.allclose(out.logmu, lat.logmu)
    assert np.allclose(out.dispersion.loc["2017-06-01":], lat.dispersion.loc["2017-06-01":] / 4)


@pytest.mark.parametrize("det,th", [(CUSUM(), 8.0), (PageHinkley(0.25), 15.0), (EWMA(0.1), 3.5)])
def test_mean_detectors_fire_after_a_shift_and_rarely_before(det, th):
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(size=2000), rng.normal(1.5, 1, size=200)]
    alarms = run_alarms(det, x, th)
    assert (alarms < 2000).sum() <= 6  # few false alarms in 2,000 null steps
    post = alarms[alarms >= 2000]
    assert len(post) and post[0] - 2000 < 30


def test_scale_cusum_detects_variance_increase():
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(size=1000), rng.normal(0, 2.5, size=200)]
    alarms = run_alarms(ScaleCUSUM(0.5), x, 12.0)
    assert (alarms < 1000).sum() <= 2 and (alarms >= 1000).any()


def test_rolling_ks_flags_non_uniform_pit():
    rng = np.random.default_rng(3)
    det = RollingKSUniform(28)
    null = [det.update(u) for u in rng.uniform(size=500)]
    det.reset()
    bad = [det.update(u) for u in rng.beta(4, 4, size=200)]
    assert np.mean(bad[30:]) > 1.5 * np.mean(null[30:])


def test_psi_zero_for_same_distribution_large_for_shift():
    rng = np.random.default_rng(4)
    a = rng.normal(size=2000)
    assert psi(a, rng.normal(size=2000)) < 0.02
    assert psi(a, rng.normal(1, 1, size=2000)) > 0.3


def _hist(n_series=1, horizon=1):
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    y = pd.DataFrame(1.0, index=idx, columns=[f"s{i}" for i in range(n_series)])
    hol = pd.Series(False, index=pd.date_range("2020-01-01", periods=20))
    return History(y, idx[-1], horizon, hol, None)


def test_aci_restores_coverage_of_too_narrow_intervals():
    """Forecasts claim N(0, 1) on the log scale but outcomes have sd 2; ACI must fix coverage."""
    from scipy import stats

    rng = np.random.default_rng(5)
    hist = _hist()
    cal = ConformalRecalibrator(["s0"], 1, "aci", gamma=0.02, window=200)
    zq = stats.norm.ppf(LEVELS)[None, None, :]
    hits = []
    for _ in range(3000):
        raw = Forecast.from_log_quantiles(hist, zq + 3.0)
        issued = cal.adjust(raw)
        y = np.expm1(3.0 + rng.normal(0, 2.0))
        lo, hi = issued.q[0, 0, 1], issued.q[0, 0, 11]  # 90% interval
        hits.append(lo <= y <= hi)
        row = {"series": "s0", "h": 1, "y": y}
        row.update({f"q{lv:g}": v for lv, v in zip(LEVELS, issued.q[0, 0])})
        row.update({f"rq{lv:g}": v for lv, v in zip(LEVELS, raw.q[0, 0])})
        cal.update(pd.DataFrame([row]))
    assert np.mean(hits[:30]) < 0.75  # raw coverage ~59%
    assert np.mean(hits[500:]) == pytest.approx(0.90, abs=0.03)


def test_origins_keep_targets_inside_period():
    o = origins("2020-01-01", "2020-01-31", horizon=7)
    assert o[0] == pd.Timestamp("2020-01-01") and o[-1] == pd.Timestamp("2020-01-24")


def test_splits_periods():
    s = Splits.from_dict(
        {"train_end": "2018-12-31", "val_end": "2020-12-31", "test_end": "2022-10-31"}
    )
    assert s.period("val") == (pd.Timestamp("2018-12-31"), pd.Timestamp("2020-12-31"))
    assert s.tune_start == pd.Timestamp("2018-07-03")


def test_test_lock_refuses_second_scoring(tmp_path):
    lock = TestLock(tmp_path / "lock.json")
    lock.acquire("melbourne")
    with pytest.raises(RuntimeError, match="already scored"):
        lock.acquire("melbourne")
    lock.acquire("melbourne", force=True)
