import numpy as np
import pandas as pd
from scipy.optimize import minimize

rng = np.random.default_rng(7)
true_mu, true_sigma = 5.0, 2.0
y = rng.normal(true_mu, true_sigma, size=10_000)

# by formula
mu_formula = y.mean()
var_formula = np.mean((y - mu_formula) ** 2)


# by numerically minimizing the negative log-likelihood
def nll(params):
    mu, log_sigma = params
    sigma2 = np.exp(2 * log_sigma)
    return np.mean(0.5 * np.log(2 * np.pi * sigma2) + (y - mu) ** 2 / (2 * sigma2))


res = minimize(nll, x0=[0.0, 0.0], method="BFGS")
mu_num, var_num = res.x[0], np.exp(2 * res.x[1])

print(f"formula   : mu={mu_formula:.6f}  var={var_formula:.6f}")
print(f"numerical : mu={mu_num:.6f}  var={var_num:.6f}   (converged: {res.success})")
print(f"np.var ddof=0: {np.var(y):.6f} | ddof=1: {np.var(y, ddof=1):.6f}")

print(f"pandas .var() default: {pd.Series(y).var():.6f}  <- ddof=1!")

# small-sample bias of the MLE variance
sims = rng.normal(0, 1, size=(100_000, 5))
print(
    "n=5: mean of MLE var =",
    round(sims.var(axis=1).mean(), 3),
    "(theory (n-1)/n = 0.8)",
)
