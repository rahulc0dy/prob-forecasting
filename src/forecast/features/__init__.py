"""Feature builders.

Calendar features are known-future: they depend only on the target date.
Lag features depend only on observations at or before the forecast origin. They are always built from a
History, which holds no data after the origin, and tests/test_leakage.py checks this.
"""

from forecast.features.calendar import calendar_features
from forecast.features.lags import DirectFeatures

__all__ = ["DirectFeatures", "calendar_features"]
