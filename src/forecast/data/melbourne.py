"""City of Melbourne Pedestrian Counting System: a real daily panel with documented COVID-19 drift.

Source: frozen archive May 2009 - Oct 2022 (counts per hour), City of Melbourne Open Data, CC BY.
The archive is pinned by SHA-256, so every run uses identical bytes.
"""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import holidays as holidays_lib
import numpy as np
import pandas as pd

from forecast.core import Panel

URL = (
    "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/"
    "pedestrian-counting-system-monthly-counts-per-hour/attachments/"
    "pedestrian_counting_system_monthly_counts_per_hour_may_2009_to_14_dec_2022_csv_zip"
)
SHA256 = "5fa1d8fd8a50b0b2eededb85149a541336c2cfe1ab53706a0dbb1e81a526bc8a"
LICENCE = "CC BY (City of Melbourne Open Data)"
MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ],
        1,
    )
}

# Melbourne stay-at-home lockdowns (start, end inclusive). Approximate dates from public reporting
# (Victorian Government announcements); used as approximate real change points, not exact labels.
LOCKDOWNS = [
    ("2020-03-31", "2020-05-12"),
    ("2020-07-09", "2020-10-27"),
    ("2021-02-13", "2021-02-17"),
    ("2021-05-28", "2021-06-10"),
    ("2021-07-16", "2021-07-27"),
    ("2021-08-05", "2021-10-21"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "archive.zip"
    if not path.exists():
        print(f"downloading {URL} ...")
        urllib.request.urlretrieve(URL, path)
    digest = sha256(path)
    if digest != SHA256:
        raise RuntimeError(f"{path} has sha256 {digest}, expected {SHA256}; delete it and retry")
    return path


def daily_counts(zip_path: Path) -> pd.DataFrame:
    """Daily totals per sensor. A day with fewer than 24 hourly readings is treated as missing."""
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
        df = pd.read_csv(
            z.open(name), usecols=["Year", "Month", "Mdate", "Sensor_ID", "Hourly_Counts"]
        )
    df["date"] = pd.to_datetime(dict(year=df.Year, month=df.Month.map(MONTHS), day=df.Mdate))
    g = df.groupby(["date", "Sensor_ID"])["Hourly_Counts"].agg(["size", "sum"])
    y = g["sum"].where(g["size"] == 24).unstack("Sensor_ID")
    y.columns = [str(c) for c in y.columns]  # parquet needs string column names
    return y.asfreq("D")


def mask_outages(y: pd.DataFrame, frac: float = 0.05, weeks: int = 4) -> pd.DataFrame:
    """Treat sensor outages as missing.

    The archive records some outages as days with all 24 hours present but zero (or
    near-zero) counts. A day counts as an outage if its total is 0, or below ``frac``
    of the median of the same weekday over the previous ``weeks`` weeks. Comparing like
    with like keeps quiet Sundays at office-district sensors from being flagged, and
    the reference uses past days only, so the rule never looks ahead. It is applied
    twice so that the days of a long outage do not drag the reference down.
    """
    y = y.mask(y <= 0)
    for _ in range(2):
        ref = y.groupby(y.index.day_of_week, group_keys=False).apply(
            lambda g: g.shift(1).rolling(weeks, min_periods=2).median()
        )
        y = y.mask(y < frac * ref.reindex(y.index))
    return y


def select_and_impute(y: pd.DataFrame, start: str, end: str, min_coverage: float):
    """Keep sensors with enough valid days; fill gaps from the same weekday in past weeks.

    Missing days are filled with the value from one week earlier, repeated for long gaps,
    so an imputed value only uses data from before it. Gaps at the very start of the
    range, before any valid value of that weekday, are filled backward from the first
    valid week; they lie years before the first forecast origin.
    """
    y = mask_outages(y.loc[start:end])
    keep = y.notna().mean() >= min_coverage
    y = y.loc[:, keep]
    y.columns = [f"s{c:02d}" for c in y.columns]
    missing = y.isna()
    filled = y.copy()
    for _ in range(400):  # long gaps: repeat the weekly fill until nothing more fills
        before = int(filled.isna().sum().sum())
        if before == 0:
            break
        filled = filled.fillna(filled.shift(7))
        if int(filled.isna().sum().sum()) == before:
            break
    if filled.isna().any().any():  # leading gaps only
        assert filled.groupby(filled.index.day_of_week).ffill().isna().equals(filled.isna())
        for _ in range(400):
            if not filled.isna().any().any():
                break
            filled = filled.fillna(filled.shift(-7))
    return filled, missing


def vic_holidays(start: str, end: str) -> pd.Series:
    dates = pd.date_range(start, end, freq="D")
    hol = holidays_lib.Australia(subdiv="VIC", years=range(dates[0].year, dates[-1].year + 1))
    return pd.Series([d.date() in hol for d in dates], index=dates)


def load(
    raw_dir="data/raw/melbourne",
    processed="data/processed/melbourne_daily.parquet",
    start="2015-01-01",
    end="2022-10-31",
    min_coverage=0.95,
) -> Panel:
    processed = Path(processed)
    if processed.exists():
        y = pd.read_parquet(processed)
    else:
        y = daily_counts(download(Path(raw_dir)))
        processed.parent.mkdir(parents=True, exist_ok=True)
        y.to_parquet(processed)
    y = y.asfreq("D")
    y.columns = [int(c) for c in y.columns]
    filled, missing = select_and_impute(y, start, end, min_coverage)
    filled = filled.astype(float)
    filled.index.freq = "D"
    hol_end = (pd.Timestamp(end) + pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    return Panel(
        "melbourne",
        filled,
        vic_holidays(start, hol_end),
        imputed=missing,
        meta={
            "licence": LICENCE,
            "source": URL,
            "lockdowns": LOCKDOWNS,
            "missing_fraction": float(np.mean(missing.values)),
        },
    )
