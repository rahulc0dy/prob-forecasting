import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/raw/sample_daily.csv", parse_dates=["date"], index_col="date")
print(type(df.index).__name__, "| sorted:", df.index.is_monotonic_increasing)

daily = df["sales"].asfreq("D")
print(
    "rows:",
    len(df),
    "-> after asfreq:",
    len(daily),
    "| missing days:",
    int(daily.isna().sum()),
)

weekly = daily.resample("W").mean()
roll7 = daily.rolling(window=7, min_periods=4).mean()
roll7_centered = daily.rolling(window=7, min_periods=4, center=True).mean()

day = pd.Timestamp("2023-03-15")
print("trailing mean at", day.date(), ":", round(roll7[day], 3))
print("centered mean at", day.date(), ":", round(roll7_centered[day], 3))
print(weekly.head(3))

fig, ax = plt.subplots(figsize=(10, 4))
daily.plot(ax=ax, alpha=0.4, label="daily")
roll7.plot(ax=ax, label="7-day rolling mean")
weekly.plot(ax=ax, marker="o", markersize=3, label="weekly mean")
ax.legend()
fig.savefig("reports/figures/phase0_a.png", dpi=120, bbox_inches="tight")
