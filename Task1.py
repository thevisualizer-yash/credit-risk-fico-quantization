import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from datetime import timedelta

# -----------------------------
# 1. Load and prepare the data
# -----------------------------
df = pd.read_csv("/mnt/data/Nat_Gas.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Use numeric time for interpolation
df["t"] = (df["Date"] - df["Date"].min()).dt.days

# -----------------------------
# 2. Visualize historical data
# -----------------------------
plt.figure()
plt.plot(df["Date"], df["Price"])
plt.title("Monthly Natural Gas Prices (End-of-Month)")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# -----------------------------
# 3. Seasonality estimation
# -----------------------------
df["Month"] = df["Date"].dt.month

monthly_avg = df.groupby("Month")["Price"].mean()
overall_avg = df["Price"].mean()

seasonal_index = monthly_avg / overall_avg

# Normalize (mean = 1)
seasonal_index = seasonal_index / seasonal_index.mean()

# -----------------------------
# 4. De-seasonalize prices
# -----------------------------
df["Deseasonalized"] = df.apply(
    lambda x: x["Price"] / seasonal_index.loc[x["Month"]],
    axis=1
)

# -----------------------------
# 5. Interpolation on trend
# -----------------------------
interp_trend = interp1d(
    df["t"],
    df["Deseasonalized"],
    kind="linear",
    fill_value="extrapolate"
)

# -----------------------------
# 6. Price estimation function
# -----------------------------
def estimate_gas_price(input_date):
    """
    Estimate natural gas price for any date:
    - historical
    - or up to one year beyond last data point
    """
    input_date = pd.to_datetime(input_date)

    max_allowed_date = df["Date"].max() + pd.DateOffset(years=1)
    min_allowed_date = df["Date"].min()

    if not (min_allowed_date <= input_date <= max_allowed_date):
        raise ValueError("Date outside supported range.")

    t = (input_date - df["Date"].min()).days
    month = input_date.month

    base_price = interp_trend(t)
    seasonal_factor = seasonal_index.loc[month]

    return float(base_price * seasonal_factor)

# -----------------------------
# 7. Example usage
# -----------------------------
example_dates = [
    "2021-06-15",
    "2023-12-01",
    "2025-06-30"  # extrapolated
]

for d in example_dates:
    print(d, "-> Estimated Price:", round(estimate_gas_price(d), 2))
