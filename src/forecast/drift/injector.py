"""Controlled drift on the latent log-mean (before sampling), with exact ground-truth labels.

Each drift is a dict: {"type": ..., "start": date, "series": list|None, ...params}.
Types and parameters:
    abrupt     magnitude (relative change, e.g. -0.3)
    gradual    magnitude, duration (days to reach the full change)
    seasonal   weekend (log change added to Fri/Sat/Sun, with the opposite on Mon-Thu)
    recurring  magnitude, on (days), off (days), cycles
    variance   factor (multiplies the extra-Poisson sd; dispersion k -> k / factor^2)
    phase      shift (days the weekly profile moves; the held-out type in the benchmark)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DRIFT_TYPES = ("abrupt", "gradual", "seasonal", "recurring", "variance", "phase")


def inject(latent, drifts) -> tuple[object, pd.DataFrame]:
    latent = latent.copy()
    rows = []
    for d in drifts:
        cols = d.get("series") or list(latent.logmu.columns)
        start = pd.Timestamp(d["start"])
        idx = latent.logmu.index
        after = idx >= start
        kind = d["type"]
        lm = latent.logmu
        if kind == "abrupt":
            lm.loc[after, cols] += np.log1p(d["magnitude"])
            rows.append((kind, start, pd.NaT, d["magnitude"]))
        elif kind == "gradual":
            frac = np.clip(np.asarray((idx - start).days) / d["duration"], 0, 1)
            lm.loc[:, cols] = lm[cols].values + (frac * np.log1p(d["magnitude"]))[:, None]
            rows.append((kind, start, start + pd.Timedelta(days=d["duration"]), d["magnitude"]))
        elif kind == "seasonal":
            w = np.where(np.asarray(idx.day_of_week) >= 4, d["weekend"], -d["weekend"] * 3 / 4)
            lm.loc[after, cols] += w[after][:, None]
            rows.append((kind, start, pd.NaT, d["weekend"]))
        elif kind == "recurring":
            day = start
            for _ in range(d["cycles"]):
                end = day + pd.Timedelta(days=d["on"])
                on = (idx >= day) & (idx < end)
                lm.loc[on, cols] += np.log1p(d["magnitude"])
                rows.append((kind, day, end, d["magnitude"]))
                day = end + pd.Timedelta(days=d["off"])
        elif kind == "variance":
            latent.dispersion.loc[after, cols] /= d["factor"] ** 2
            rows.append((kind, start, pd.NaT, d["factor"]))
        elif kind == "phase":
            weekly = latent.weekly[cols].values  # 7 x s
            dow = np.asarray(idx.day_of_week)
            shifted = weekly[(dow - d["shift"]) % 7]
            lm.loc[after, cols] += (shifted - weekly[dow])[after]
            rows.append((kind, start, pd.NaT, d["shift"]))
        else:
            raise ValueError(f"unknown drift type {kind!r}; choose from {DRIFT_TYPES}")
    labels = pd.DataFrame(rows, columns=["type", "start", "end", "magnitude"])
    return latent, labels
