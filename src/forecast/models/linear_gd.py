import numpy as np


class LinearRegressionGD:
    """Linear regression fit by batch gradient descent on the mean squared error."""

    def __init__(self, lr=0.1, n_iter=5000, tol=1e-10, standardize=True):
        self.lr = lr
        self.n_iter = n_iter
        self.tol = tol
        self.standardize = standardize

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape

        # Standardize so every direction of the loss "bowl" has similar steepness
        if self.standardize:
            self._mu = X.mean(axis=0)
            self._sd = X.std(axis=0)
            self._sd[self._sd == 0] = 1.0  # a constant column would divide by 0
            Xs = (X - self._mu) / self._sd
        else:
            self._mu, self._sd = np.zeros(d), np.ones(d)
            Xs = X

        # Gradient descent on L(w, b) = 1/(2n) * sum((X w + b - y)^2)
        w = np.zeros(d)
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.n_iter):
            resid = Xs @ w + b - y  # prediction error, shape (n,)
            self.loss_history_.append(0.5 * np.mean(resid**2))
            grad_w = Xs.T @ resid / n  # dL/dw, shape (d, )
            grad_b = resid.mean()  # dL/db
            w -= self.lr * grad_w
            b -= self.lr * grad_b
            if np.sqrt(grad_w @ grad_w + grad_b**2) < self.tol:
                break

        # Convert the weights back to the original (unstandardized) units of X
        self.coef_ = w / self._sd
        self.intercept_ = b - np.sum(w * self._mu / self._sd)
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
