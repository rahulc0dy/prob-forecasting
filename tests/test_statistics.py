import numpy as np
import pytest
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima_process import arma2ma

from forecast.statistics.ar import ar_forecast, fit_ols, psi_weights, select_order
from forecast.statistics.kalman import LocalLevelSeasonal, kf_predict, kf_update

PHI = np.array([0.6, -0.3])
C = 1.0


def simulate_ar2(n, seed):
    rng = np.random.default_rng(seed)
    z = np.zeros(n + 200)
    for t in range(2, len(z)):
        z[t] = C + PHI @ z[t - 2 : t][::-1] + rng.normal()
    return z[200:]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ar_recovers_simulated_coefficients(seed):
    z = simulate_ar2(5000, seed)
    coef, sigma2, n = fit_ols(z, 2)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(np.cov(np.c_[z[1:-1], z[:-2]].T) * n)))
    assert np.all(np.abs(coef[1:] - PHI) < 4 * se)
    assert sigma2 == pytest.approx(1.0, rel=0.06)


def test_ar_matches_statsmodels():
    z = simulate_ar2(800, 3)
    coef, _, _ = fit_ols(z, 2)
    ref = AutoReg(z, lags=2, trend="c").fit()
    np.testing.assert_allclose(coef, ref.params, atol=1e-10)


def test_aic_selects_true_order():
    picks = [select_order(simulate_ar2(2000, s), pmax=8, criterion="bic") for s in range(5)]
    assert picks.count(2) >= 4


def test_psi_weights_match_statsmodels():
    np.testing.assert_allclose(psi_weights(PHI, 10), arma2ma(np.r_[1, -PHI], [1], 10), atol=1e-12)


def test_ar_forecast_matches_statsmodels():
    z = simulate_ar2(600, 4)
    coef, sigma2, _ = fit_ols(z, 2)
    mean, _ = ar_forecast(z, coef, sigma2, 10)
    ref = AutoReg(z, lags=2, trend="c").fit().predict(start=len(z), end=len(z) + 9)
    np.testing.assert_allclose(mean, ref, atol=1e-9)


def test_kalman_steps_keep_covariance_symmetric_psd():
    ssm = LocalLevelSeasonal(7)
    kf = ssm.filter_for(0.05, 0.01)
    x, P = ssm.initial(0.0)
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, P = kf_predict(x, P, kf.F, kf.Q)
        x, P, _, _ = kf_update(x, P, rng.normal(), kf.Hrow, kf.R)
        np.testing.assert_allclose(P, P.T, atol=1e-9)
        assert np.linalg.eigvalsh(P).min() > -1e-9


def simulate_structural(n, q_level, q_season, rng):
    ssm = LocalLevelSeasonal(7)
    x = np.zeros(7)
    x[1:] = rng.normal(0, 1, 6)
    states, obs = [], []
    for _ in range(n):
        x = ssm.F @ x
        x[0] += rng.normal(0, np.sqrt(q_level))
        x[1] += rng.normal(0, np.sqrt(q_season))
        states.append(x.copy())
        obs.append(ssm.Hrow @ x + rng.normal())
    return np.array(states), np.array(obs)


def test_kalman_covariance_matches_empirical_error():
    """With the true model, the filter's P must match the actual state error variance."""
    rng = np.random.default_rng(1)
    ssm = LocalLevelSeasonal(7)
    kf = ssm.filter_for(0.1, 0.02)
    z_err, innov = [], []
    for _ in range(400):
        states, obs = simulate_structural(120, 0.1, 0.02, rng)
        x, P, v, S = kf.filter(obs, *ssm.initial(obs[0]))
        z_err.append((states[-1, 0] - x[0]) / np.sqrt(P[0, 0]))
        innov.append(v[20:] / np.sqrt(S[20:]))
    assert np.var(z_err) == pytest.approx(1.0, abs=0.2)
    assert np.var(np.concatenate(innov)) == pytest.approx(1.0, abs=0.05)


def test_kalman_mle_recovers_level_variance():
    rng = np.random.default_rng(2)
    _, obs = simulate_structural(1500, 0.2, 0.0, rng)
    q_level, q_season, s2 = LocalLevelSeasonal(7).fit(obs)
    assert q_level == pytest.approx(0.2, rel=0.5)
    assert s2 == pytest.approx(1.0, rel=0.2)
