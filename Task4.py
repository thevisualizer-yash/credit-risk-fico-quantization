import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. Load Data
# --------------------------------------------------

df = pd.read_csv("/mnt/data/Task 3 and 4_Loan_Data (1).csv")

# Assume:
# - 'FICO' column contains FICO scores
# - 'Default' column is 1 if defaulted, 0 otherwise

df = df[["FICO", "Default"]].sort_values("FICO").reset_index(drop=True)

fico = df["FICO"].values
defaults = df["Default"].values
n = len(df)

# --------------------------------------------------
# 2. Precompute cumulative statistics
# --------------------------------------------------

cum_defaults = np.cumsum(defaults)
cum_total = np.arange(1, n + 1)

def bucket_log_likelihood(i, j):
    """
    Log-likelihood for bucket covering indices [i, j)
    """
    ni = j - i
    if ni == 0:
        return -np.inf

    ki = cum_defaults[j - 1] - (cum_defaults[i - 1] if i > 0 else 0)

    # Avoid log(0)
    pi = max(min(ki / ni, 1 - 1e-6), 1e-6)

    return ki * np.log(pi) + (ni - ki) * np.log(1 - pi)

# --------------------------------------------------
# 3. Dynamic Programming for Optimal Buckets
# --------------------------------------------------

def optimal_fico_buckets(num_buckets):
    dp = np.full((num_buckets + 1, n + 1), -np.inf)
    split = np.zeros((num_buckets + 1, n + 1), dtype=int)

    dp[0, 0] = 0

    for k in range(1, num_buckets + 1):
        for j in range(1, n + 1):
            for i in range(k - 1, j):
                ll = dp[k - 1, i] + bucket_log_likelihood(i, j)
                if ll > dp[k, j]:
                    dp[k, j] = ll
                    split[k, j] = i

    # Recover bucket boundaries
    boundaries = []
    j = n
    for k in range(num_buckets, 0, -1):
        i = split[k, j]
        boundaries.append((i, j))
        j = i

    return boundaries[::-1]

# --------------------------------------------------
# 4. Build Rating Map
# --------------------------------------------------

def build_rating_map(num_buckets):
    buckets = optimal_fico_buckets(num_buckets)

    rating_table = []

    for rating, (i, j) in enumerate(buckets, start=1):
        bucket_fico_min = fico[i]
        bucket_fico_max = fico[j - 1]
        ni = j - i
        ki = defaults[i:j].sum()
        pd_bucket = ki / ni

        rating_table.append({
            "Rating": rating,  # lower rating = better credit
            "FICO_Min": bucket_fico_min,
            "FICO_Max": bucket_fico_max,
            "PD": round(pd_bucket, 4),
            "Count": ni
        })

    return pd.DataFrame(rating_table)

# --------------------------------------------------
# 5. Rating Assignment Function
# --------------------------------------------------

def assign_rating(fico_score, rating_table):
    row = rating_table[
        (rating_table["FICO_Min"] <= fico_score) &
        (fico_score <= rating_table["FICO_Max"])
    ]
    if row.empty:
        raise ValueError("FICO score out of range")
    return int(row["Rating"].values[0])

# --------------------------------------------------
# 6. Example Usage
# --------------------------------------------------

rating_table = build_rating_map(num_buckets=6)
print(rating_table)

example_fico = 720
example_rating = assign_rating(example_fico, rating_table)

print("FICO:", example_fico, "→ Rating:", example_rating)
