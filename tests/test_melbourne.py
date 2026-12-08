import numpy as np
import pandas as pd

from forecast.data.melbourne import mask_outages, select_and_impute


def _weekly_panel(days=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=days, freq="D")
    weekly = np.where(idx.day_of_week >= 5, 1_500.0, 20_000.0)  # quiet weekends
    y = pd.DataFrame({1: weekly * rng.uniform(0.9, 1.1, days), 2: weekly}, index=idx)
    return y


def test_zero_and_near_zero_days_are_outages():
    y = _weekly_panel()
    y.iloc[100, 0] = 0.0
    y.iloc[120, 0] = 30.0  # far below its weekday's usual level
    out = mask_outages(y)
    assert np.isnan(out.iloc[100, 0]) and np.isnan(out.iloc[120, 0])
    assert out.iloc[:, 1].notna().all()


def test_quiet_weekends_are_not_outages():
    y = _weekly_panel()
    out = mask_outages(y)
    assert out.notna().all().all()  # weekend/weekday ratio 0.075 is normal here


def test_imputation_uses_only_the_past():
    y = _weekly_panel()
    y.iloc[150:160, 0] = np.nan
    cut = y.index[155]
    filled, missing = select_and_impute(y, "2018-01-01", "2018-12-31", 0.5)
    y2 = y.copy()
    y2.loc[y2.index > cut] *= 3.0  # change everything after the cut
    filled2, _ = select_and_impute(y2, "2018-01-01", "2018-12-31", 0.5)
    pd.testing.assert_frame_equal(filled.loc[:cut], filled2.loc[:cut])
    assert missing.iloc[150:160, 0].all() and not filled.isna().any().any()
