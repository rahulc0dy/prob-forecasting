import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from forecast.models.linear_gd import LinearRegressionGD

TRUE_W = np.array([2.0, -1.0, 0.5])
TRUE_B = 3.0


def make_data(seed, n=300, scales=(1.0, 1.0, 1.0), noise=0.5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3)) * np.array(scales)
    y = X @ TRUE_W + TRUE_B + rng.normal(0, noise, size=n)
    return X, y


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_sklearn(seed):
    X, y = make_data(seed)
    mine = LinearRegressionGD().fit(X, y)
    ref = LinearRegression().fit(X, y)
    np.testing.assert_allclose(mine.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(mine.intercept_, ref.intercept_, atol=1e-6)


def test_matches_sklearn_when_feature_scales_differ_wildly():
    X, y = make_data(0, scales=(1.0, 1000.0, 1.0))
    mine = LinearRegressionGD().fit(X, y)
    ref = LinearRegression().fit(X, y)
    np.testing.assert_allclose(mine.coef_, ref.coef_, rtol=1e-6, atol=1e-8)


def test_noiseless_data_recovers_true_parameters():
    X, y = make_data(0, noise=0.0)
    model = LinearRegressionGD().fit(X, y)
    np.testing.assert_allclose(model.coef_, TRUE_W, atol=1e-6)
    assert model.intercept_ == pytest.approx(TRUE_B, abs=1e-6)


def test_loss_never_increases():
    X, y = make_data(0)
    losses = np.array(LinearRegressionGD(n_iter=200).fit(X, y).loss_history_)
    assert np.all(np.diff(losses) <= 1e-12)


def test_predict_returns_one_value_per_row():
    X, y = make_data(0, n=50)
    assert LinearRegressionGD().fit(X, y).predict(X).shape == (50,)
