import numpy as np
import pytest
from scipy import stats

from forecast.core import LEVELS
from forecast.eval.metrics import (
    crps_from_quantiles,
    crps_gaussian,
    interval_index,
    log1p_normal_nll,
    pinball,
    pit_values,
)
from forecast.eval.significance import block_bootstrap_ci, diebold_mariano, holm


def test_pinball_known_values():
    q = np.array([[1.0, 2.0]])
    lv = np.array([0.1, 0.9])
    np.testing.assert_allclose(pinball(np.array([3.0]), q, lv), [[0.2, 0.9]])
    np.testing.assert_allclose(pinball(np.array([0.0]), q, lv), [[0.9, 0.2]])


def test_quantile_crps_close_to_exact_gaussian_crps():
    rng = np.random.default_rng(0)
    y = rng.normal(size=5000)
    q = np.broadcast_to(stats.norm.ppf(LEVELS), (5000, len(LEVELS)))
    approx = crps_from_quantiles(y, q).mean()
    exact = crps_gaussian(y, 0.0, 1.0).mean()
    assert approx == pytest.approx(exact, rel=0.05)


def test_crps_prefers_the_true_distribution():
    rng = np.random.default_rng(1)
    y = rng.normal(size=5000)
    z = stats.norm.ppf(LEVELS)
    good = crps_from_quantiles(y, np.broadcast_to(z, (5000, 13))).mean()
    wide = crps_from_quantiles(y, np.broadcast_to(3 * z, (5000, 13))).mean()
    biased = crps_from_quantiles(y, np.broadcast_to(z + 1, (5000, 13))).mean()
    assert good < wide and good < biased


def test_pit_is_uniform_for_calibrated_forecasts():
    rng = np.random.default_rng(2)
    y = rng.normal(size=20000)
    pit_exact = pit_values(np.expm1(y), None, loc=np.zeros_like(y), scale=np.ones_like(y))
    pit_grid = pit_values(y, np.broadcast_to(stats.norm.ppf(LEVELS), (20000, 13)))
    for pit in (pit_exact, pit_grid):
        assert stats.kstest(pit, "uniform").statistic < 0.03


def test_log1p_normal_nll_integrates_to_one():
    y = np.arange(0, 20000, 0.5)
    dens = np.exp(-log1p_normal_nll(y, np.full_like(y, 5.0), np.full_like(y, 0.5)))
    assert np.trapezoid(dens, y) == pytest.approx(1.0, abs=1e-3)


def test_interval_index_on_grid():
    assert LEVELS[list(interval_index(0.9))].tolist() == [0.05, 0.95]
    with pytest.raises(ValueError):
        interval_index(0.5)


def test_diebold_mariano_detects_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 1, 500)
    _, p_same = diebold_mariano(a, a + rng.normal(0, 0.01, 500))
    stat, p_diff = diebold_mariano(a, a + 0.5 + rng.normal(0, 0.5, 500))
    assert p_same > 0.01 and p_diff < 1e-6 and stat < 0


def test_holm_adjustment():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_block_bootstrap_covers_true_mean():
    rng = np.random.default_rng(4)
    e = rng.normal(size=600)
    d = np.convolve(e, np.ones(10) / 10, mode="same") + 0.3
    lo, hi = block_bootstrap_ci(d, block=30)
    assert lo < 0.3 < hi
