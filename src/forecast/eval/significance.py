"""Comparing forecasters: Diebold-Mariano with HAC variance, Holm correction, block bootstrap."""

from __future__ import annotations

import numpy as np
from scipy import stats


def newey_west_var(d: np.ndarray, lag: int) -> float:
    """Long-run variance of the mean of d with Bartlett weights."""
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return max(v, 1e-300)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> tuple[float, float]:
    """Test equal expected loss. Returns (statistic, two-sided p-value).

    Negative statistic: model a has lower loss. Uses lag h-1 (the MA order of optimal h-step errors)
    with the Harvey, Leybourne & Newbold (1997) small-sample correction and a t(n-1) reference.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    stat = d.mean() / np.sqrt(newey_west_var(d, max(h - 1, 0)) / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def block_bootstrap_ci(
    d: np.ndarray, block: int = 28, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Moving-block bootstrap CI for the mean of a dependent series d."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    n = len(d)
    block = min(block, n)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
