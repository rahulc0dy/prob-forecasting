import numpy as np
from sklearn.linear_model import LinearRegression

from forecast.models.linear_gd import LinearRegressionGD

rng = np.random.default_rng(42)
n = 500
X = rng.normal(size=(n, 3))
true_w, true_b = np.array([2.0, -1.0, 0.5]), 3.0
y = X @ true_w + true_b + rng.normal(0, 0.5, size=n)

mine = LinearRegressionGD().fit(X, y)
ref = LinearRegression().fit(X, y)

print("mine         :", mine.coef_.round(6), round(mine.intercept_, 6))
print("iterations   :", len(mine.loss_history_))
print("sklearn      :", ref.coef_.round(6), round(ref.intercept_, 6))
coef_diff = np.abs(mine.coef_ - ref.coef_).max()
print("max abs diff :", max(coef_diff, abs(mine.intercept_ - ref.intercept_)))

# one featre on a much larger scale, no standardization
X_bad = X.copy()
X_bad[:, 0] *= 1000
with np.errstate(all="ignore"):
    broken = LinearRegressionGD(standardize=False, n_iter=200).fit(X_bad, y)
print("unscaled loss after 200 steps:", broken.loss_history_[-1])
fixed = LinearRegressionGD(standardize=True).fit(X_bad, y)
ref_bad = LinearRegression().fit(X_bad, y)
print(
    "standardized matches sklearn:", np.allclose(fixed.coef_, ref_bad.coef_, atol=1e-6)
)
