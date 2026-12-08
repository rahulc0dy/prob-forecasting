"""Known-future calendar features for a set of target dates."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calendar_features(dates: pd.DatetimeIndex, holidays: pd.Series) -> pd.DataFrame:
    hol = holidays.reindex(dates, fill_value=False).astype(float).values
    before = holidays.reindex(dates + pd.Timedelta(days=1), fill_value=False).astype(float).values
    after = holidays.reindex(dates - pd.Timedelta(days=1), fill_value=False).astype(float).values
    doy = 2 * np.pi * dates.dayofyear.values / 365.25
    return pd.DataFrame(
        {
            "dow": dates.day_of_week.values,
            "month": dates.month.values,
            "doy_sin": np.sin(doy),
            "doy_cos": np.cos(doy),
            "doy_sin2": np.sin(2 * doy),
            "doy_cos2": np.cos(2 * doy),
            "holiday": hol,
            "pre_holiday": before,
            "post_holiday": after,
        },
        index=dates,
    )
