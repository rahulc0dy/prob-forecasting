"""Window samples for global deep models, built from a History.

Sample at origin position t (one per series and t):
    past     (L, 1 + 7): log1p(y) over t-L+1..t minus the window's last-28-day mean, + weekday one-hot
    future   (H, C):     known-future covariates of the target days (weekday, holiday, promo, season)
    target   (H,):       log1p(y) over t+1..t+H minus the same level
The input range is explicit, so a sample never reads past its origin.
"""

from __future__ import annotations

import numpy as np

from forecast.core import History
from forecast.features.calendar import calendar_features


def _covariates(hist: History):
    dates = hist.y.index.append(hist.target_dates)
    cal = calendar_features(dates, hist.holidays)
    dow = np.eye(7)[cal["dow"].to_numpy()]
    fut = [dow, cal[["holiday", "pre_holiday", "post_holiday", "doy_sin", "doy_cos"]].to_numpy()]
    promo = None
    if hist.promo is not None:
        promo = hist.promo.reindex(dates).fillna(0.0).to_numpy()
    return dow, np.hstack(fut), promo


def make_windows(
    hist: History, lookback: int, positions: np.ndarray | None = None, with_target: bool = True
):
    """Arrays (past, future, target, level, series_index, origin_position) for all series."""
    z = np.log1p(hist.y.to_numpy(float))
    T, S = z.shape
    H = hist.horizon
    dow, fut, promo = _covariates(hist)
    if positions is None:
        positions = np.arange(lookback - 1, T - H) if with_target else np.array([T - 1])
    past, future, target, level, sid, pos = [], [], [], [], [], []
    win = positions[:, None] + np.arange(-lookback + 1, 1)
    ahead = positions[:, None] + np.arange(1, H + 1)
    for j in range(S):
        zz = z[win, j]
        lv = zz[:, -28:].mean(1)
        p = np.concatenate([(zz - lv[:, None])[..., None], dow[win]], -1)
        f = fut[ahead]
        if promo is not None:
            f = np.concatenate([f, promo[ahead, j][..., None]], -1)
        past.append(p)
        future.append(f)
        level.append(lv)
        sid.append(np.full(len(positions), j))
        pos.append(positions)
        if with_target:
            target.append(z[ahead, j] - lv[:, None])
    out = [np.concatenate(a).astype(np.float32) for a in (past, future)]
    tgt = np.concatenate(target).astype(np.float32) if with_target else None
    return out[0], out[1], tgt, np.concatenate(level), np.concatenate(sid), np.concatenate(pos)
