import numpy as np
import pandas as pd

rng = np.random.default_rng(0)

t = np.arange(365)
dates = pd.date_range("2023-01-01", periods=365, freq="D")
sales = 100 + 0.1 * t + 15 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 5, 365)

df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sales": sales.round(1)})
df = df.drop(index=rng.choice(365, size=8, replace=False))
df.to_csv("data/raw/sample_daily.csv", index=False)
print("wrote", len(df), "rows")
