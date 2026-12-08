"""Synthetic restaurant-demand panel with known structure.

Generation has three steps so that drift can be injected exactly:
    latent = make_latent(spec, rng)          # log-mean and dispersion per series and day
    latent, labels = drift.inject(latent, ...)
    panel = sample_panel(latent, rng)        # negative-binomial counts

log mu = base + trend + weekly + yearly + holiday + promo + AR(1) latent noise
Counts ~ NegBin(mean mu, dispersion k): var = mu + mu^2 / k.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from forecast.core import Panel

# Restaurant-like weekly profile, Monday..Sunday, on the log scale.
WEEKLY = np.array([-0.30, -0.22, -0.12, 0.0, 0.25, 0.38, 0.12])


@dataclass(frozen=True)
class SyntheticSpec:
    n_series: int = 20
    start: str = "2016-01-01"
    end: str = "2022-12-31"
    horizon_pad: int = 60  # holidays/promos are generated this many days past `end`
    base_range: tuple[float, float] = (60.0, 400.0)
    trend_sd: float = 0.04  # log-units per year
    yearly_amp: float = 0.12
    noise_sd: float = 0.06  # AR(1) latent noise innovation sd
    noise_phi: float = 0.6
    dispersion_range: tuple[float, float] = (25.0, 80.0)
    promo_every: tuple[int, int] = (30, 70)
    promo_len: int = 3
    promo_effect: tuple[float, float] = (0.15, 0.40)
    holidays: bool = True  # off in the drift benchmark: calendar spikes would masquerade as drift
    promotions: bool = True


@dataclass
class Latent:
    """Log-mean (dates x series), dispersion per series and day, and the known-future covariates."""

    logmu: pd.DataFrame
    dispersion: pd.DataFrame
    holidays: pd.Series  # extends past logmu's end
    promo: pd.DataFrame  # extends past logmu's end
    weekly: pd.DataFrame  # 7 x series weekly profile (for reference)

    def copy(self) -> Latent:
        return replace(self, logmu=self.logmu.copy(), dispersion=self.dispersion.copy())


def holiday_effects(dates: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """Fixed-date holidays. Returns (is_holiday flag, log effect). Christmas is a closure."""
    md = dates.strftime("%m-%d")
    effect = pd.Series(0.0, index=dates)
    table = {
        "01-01": -0.4,
        "02-14": 0.45,
        "05-10": 0.35,
        "10-31": 0.2,
        "12-24": 0.3,
        "12-25": -6.0,
        "12-31": 0.5,
    }
    for k, v in table.items():
        effect[md == k] = v
    return effect != 0, effect


def make_latent(spec: SyntheticSpec, rng: np.random.Generator) -> Latent:
    dates = pd.date_range(spec.start, spec.end, freq="D")
    ext = pd.date_range(spec.start, pd.Timestamp(spec.end) + pd.Timedelta(days=spec.horizon_pad))
    n, s = len(dates), spec.n_series
    cols = [f"r{i:02d}" for i in range(s)]
    t_years = np.arange(n) / 365.25

    base = np.log(rng.uniform(*spec.base_range, size=s))
    trend = rng.normal(0, spec.trend_sd, size=s)
    weekly = WEEKLY[:, None] + rng.normal(0, 0.05, size=(7, s))
    weekly -= weekly.mean(0)
    phase = rng.uniform(0, 2 * np.pi, size=s)
    yearly = spec.yearly_amp * np.sin(2 * np.pi * t_years[:, None] + phase)

    is_hol, hol_eff = holiday_effects(ext)
    if not spec.holidays:
        is_hol, hol_eff = is_hol & False, hol_eff * 0.0
    promo = np.zeros((len(ext), s))
    effect = rng.uniform(*spec.promo_effect, size=s)
    for j in range(s if spec.promotions else 0):
        day = int(rng.integers(0, spec.promo_every[1]))
        while day < len(ext):
            promo[day : day + spec.promo_len, j] = 1.0
            day += int(rng.integers(*spec.promo_every))

    eps = np.zeros((n, s))
    shocks = rng.normal(0, spec.noise_sd, size=(n, s))
    for i in range(1, n):
        eps[i] = spec.noise_phi * eps[i - 1] + shocks[i]

    logmu = (
        base
        + trend * t_years[:, None]
        + weekly[dates.day_of_week]
        + yearly
        + hol_eff.values[:n, None]
        + effect * promo[:n]
        + eps
    )
    k = rng.uniform(*spec.dispersion_range, size=s)
    return Latent(
        logmu=pd.DataFrame(logmu, index=dates, columns=cols),
        dispersion=pd.DataFrame(np.broadcast_to(k, (n, s)).copy(), index=dates, columns=cols),
        holidays=pd.Series(is_hol.values, index=ext),
        promo=pd.DataFrame(promo, index=ext, columns=cols),
        weekly=pd.DataFrame(weekly, columns=cols),
    )


def sample_panel(latent: Latent, rng: np.random.Generator, name="synthetic") -> Panel:
    """Negative-binomial counts with mean exp(logmu) and dispersion k (numpy: n=k, p=k/(k+mu))."""
    mu = np.exp(latent.logmu.values)
    k = latent.dispersion.values
    y = rng.negative_binomial(k, k / (k + mu)).astype(float)
    frame = pd.DataFrame(y, index=latent.logmu.index, columns=latent.logmu.columns)
    frame.index.freq = "D"
    return Panel(
        name,
        frame,
        latent.holidays,
        promo=latent.promo,
        meta={"mu": pd.DataFrame(mu, index=frame.index, columns=frame.columns)},
    )


def generate(spec: SyntheticSpec | None = None, seed: int = 0, drifts=(), name="synthetic"):
    """Convenience: latent -> optional drift -> counts. Returns (panel, drift labels)."""
    from forecast.drift.injector import inject

    rng = np.random.default_rng(seed)
    latent = make_latent(spec or SyntheticSpec(), rng)
    latent, labels = inject(latent, drifts)
    return sample_panel(latent, rng, name), labels
