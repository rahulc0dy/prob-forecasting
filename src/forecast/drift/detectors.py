"""Drift detectors.

Streaming detectors share one interface: update(x) -> statistic, reset(). The alarm threshold is applied
outside (see run_alarms), so the same statistic stream gives threshold-free AUROC and thresholded alarms.

Inputs used in this project:
  z    = Phi^-1(PIT) of the 1-step forecast: ~ N(0, 1) while the forecast is calibrated
  pit  = PIT itself: ~ Uniform(0, 1) while calibrated
  x    = raw or deseasonalised log1p(y), for the input-drift baselines (KS, PSI)
"""

from __future__ import annotations

from collections import deque

import numpy as np


class CUSUM:
    """Two-sided CUSUM for a mean shift in a standardised stream (Page 1954)."""

    restarts = True  # cumulative detector: restart after an alarm

    def __init__(self, k: float = 0.5):
        self.k = k
        self.reset()

    def reset(self):
        self.pos = self.neg = 0.0

    def update(self, x: float) -> float:
        self.pos = max(0.0, self.pos + x - self.k)
        self.neg = max(0.0, self.neg - x - self.k)
        return max(self.pos, self.neg)


class ScaleCUSUM:
    """One-sided CUSUM on z^2 - 1: detects an increase in spread (intervals too narrow)."""

    restarts = True

    def __init__(self, k: float = 0.5):
        self.k = k
        self.reset()

    def reset(self):
        self.s = 0.0

    def update(self, x: float) -> float:
        self.s = max(0.0, self.s + min(x * x, 25.0) - 1.0 - self.k)
        return self.s


class PageHinkley:
    """Two-sided Page-Hinkley test on the running mean (as in River/MOA), tolerance delta."""

    restarts = True

    def __init__(self, delta: float = 0.1):
        self.delta = delta
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self.up = self.up_min = 0.0
        self.down = self.down_max = 0.0

    def update(self, x: float) -> float:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.up += x - self.mean - self.delta
        self.down += x - self.mean + self.delta
        self.up_min = min(self.up_min, self.up)
        self.down_max = max(self.down_max, self.down)
        return max(self.up - self.up_min, self.down_max - self.down)


class EWMA:
    """EWMA control chart on a standardised stream; statistic in units of its stationary sd."""

    restarts = True

    def __init__(self, lam: float = 0.1):
        self.lam = lam
        self.sd = np.sqrt(lam / (2 - lam))
        self.reset()

    def reset(self):
        self.z = 0.0

    def update(self, x: float) -> float:
        self.z = self.lam * x + (1 - self.lam) * self.z
        return abs(self.z) / self.sd


class RollingKSUniform:
    """Kolmogorov-Smirnov distance of the last `window` PIT values from Uniform(0, 1)."""

    restarts = False  # windowed: an alarm is an upward crossing, then `window` quiet steps

    def __init__(self, window: int = 28):
        self.window = window
        self.reset()

    def reset(self):
        self.buf: deque = deque(maxlen=self.window)

    def update(self, x: float) -> float:
        self.buf.append(min(max(x, 0.0), 1.0))
        if len(self.buf) < self.window // 2:
            return 0.0
        u = np.sort(np.fromiter(self.buf, float))
        n = len(u)
        i = np.arange(1, n + 1)
        d = max(np.max(i / n - u), np.max(u - (i - 1) / n))
        return float(d * np.sqrt(n))  # scaled so thresholds don't depend on the fill level


class RollingErrorRatio:
    """Rolling mean of a loss over `window` steps divided by its mean over the first `ref` steps."""

    def __init__(self, window: int = 28, ref: int = 56):
        self.window, self.ref = window, ref
        self.reset()

    def reset(self):
        self.buf: deque = deque(maxlen=self.window)
        self.ref_vals: list[float] = []

    def update(self, x: float) -> float:
        if len(self.ref_vals) < self.ref:
            self.ref_vals.append(x)
            return 0.0
        self.buf.append(x)
        return float(np.mean(self.buf) / max(np.mean(self.ref_vals), 1e-12))


class WindowTest:
    """Two-sample test between a fixed reference window and a sliding recent window.

    The reference is the first `ref` values after reset; the statistic compares the last `window`
    values with it. test: "ks" (scaled two-sample KS) or "psi".
    """

    restarts = False

    def __init__(self, test: str = "ks", ref: int = 112, window: int = 28, bins: int = 10):
        self.test, self.ref_n, self.window, self.bins = test, ref, window, bins
        self.reset()

    def reset(self):
        self.ref: list[float] = []
        self.buf: deque = deque(maxlen=self.window)

    def update(self, x: float) -> float:
        if len(self.ref) < self.ref_n:
            self.ref.append(x)
            return 0.0
        self.buf.append(x)
        if len(self.buf) < self.window:
            return 0.0
        a, b = np.asarray(self.ref), np.fromiter(self.buf, float)
        return ks_scaled(a, b) if self.test == "ks" else psi(a, b, self.bins)


def ks_scaled(a: np.ndarray, b: np.ndarray) -> float:
    """sqrt(n_a n_b / (n_a + n_b)) * sup |F_a - F_b| (same as scipy.stats.ks_2samp's D, scaled)."""
    grid = np.concatenate([a, b])
    fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)) * np.sqrt(len(a) * len(b) / (len(a) + len(b))))


def psi(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    """Population stability index with reference-quantile bins."""
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    pb = np.histogram(b, edges)[0] / len(b) + 1e-4
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def stat_stream(detector, xs: np.ndarray) -> np.ndarray:
    """Statistic after each update, without resets (for threshold-free AUROC)."""
    detector.reset()
    return np.array([detector.update(float(x)) for x in xs])


def run_alarms(
    detector, xs: np.ndarray, threshold: float, stats: np.ndarray | None = None
) -> np.ndarray:
    """Alarm indices. Cumulative detectors restart after each alarm. Windowed detectors (restarts =
    False) alarm on an upward crossing and are silent for one window after it; `stats` (their
    no-restart statistic stream) can be passed to skip recomputation."""
    if not getattr(detector, "restarts", True):
        s = stat_stream(detector, xs) if stats is None else stats
        refractory = getattr(detector, "window", 1)
        alarms, last = [], -(10**9)
        for i in np.flatnonzero(s > threshold):
            if i - last > refractory:
                alarms.append(i)
                last = i
        return np.array(alarms, dtype=int)
    detector.reset()
    alarms = []
    for i, x in enumerate(xs):
        if detector.update(float(x)) > threshold:
            alarms.append(i)
            detector.reset()
    return np.array(alarms, dtype=int)
