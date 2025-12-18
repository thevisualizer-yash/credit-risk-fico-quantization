import pandas as pd

# ----------------------------------
# Generalized Storage Pricing Model
# ----------------------------------

def price_storage_contract_general(
    injection_schedule,
    withdrawal_schedule,
    max_storage_volume,
    max_injection_rate,
    max_withdrawal_rate,
    storage_cost_per_mmbtu_per_day,
    price_function
):
    """
    Prices a natural gas storage contract with multiple injections and withdrawals.

    Parameters
    ----------
    injection_schedule : list of tuples
        [(date, volume_mmbtu), ...]
    withdrawal_schedule : list of tuples
        [(date, volume_mmbtu), ...]
    max_storage_volume : float
        Maximum storage capacity (MMBtu)
    max_injection_rate : float
        Max injection per day (MMBtu/day)
    max_withdrawal_rate : float
        Max withdrawal per day (MMBtu/day)
    storage_cost_per_mmbtu_per_day : float
        Daily storage cost per MMBtu
    price_function : callable
        Function that returns gas price for a given date

    Returns
    -------
    dict
        Contract valuation summary
    """

    # Convert schedules to DataFrames
    inj_df = pd.DataFrame(injection_schedule, columns=["Date", "Volume"])
    wdr_df = pd.DataFrame(withdrawal_schedule, columns=["Date", "Volume"])

    inj_df["Date"] = pd.to_datetime(inj_df["Date"])
    wdr_df["Date"] = pd.to_datetime(wdr_df["Date"])

    # Combine all relevant dates
    all_dates = pd.date_range(
        start=min(inj_df["Date"].min(), wdr_df["Date"].min()),
        end=max(inj_df["Date"].max(), wdr_df["Date"].max()),
        freq="D"
    )

    inventory = 0.0
    total_cashflow = 0.0
    total_storage_cost = 0.0

    inj_map = dict(zip(inj_df["Date"], inj_df["Volume"]))
    wdr_map = dict(zip(wdr_df["Date"], wdr_df["Volume"]))

    for current_date in all_dates:

        # Injection
        if current_date in inj_map:
            vol = inj_map[current_date]
            if vol > max_injection_rate:
                raise ValueError("Injection rate exceeded on " + str(current_date.date()))
            if inventory + vol > max_storage_volume:
                raise ValueError("Storage capacity exceeded on " + str(current_date.date()))

            price = price_function(current_date)
            total_cashflow -= vol * price
            inventory += vol

        # Withdrawal
        if current_date in wdr_map:
            vol = wdr_map[current_date]
            if vol > max_withdrawal_rate:
                raise ValueError("Withdrawal rate exceeded on " + str(current_date.date()))
            if vol > inventory:
                raise ValueError("Insufficient inventory on " + str(current_date.date()))

            price = price_function(current_date)
            total_cashflow += vol * price
            inventory -= vol

        # Storage cost (charged daily on inventory)
        total_storage_cost += inventory * storage_cost_per_mmbtu_per_day

    contract_value = total_cashflow - total_storage_cost

    return {
        "Total Injection Cost ($)": round(-total_cashflow + sum(
            wdr_df["Volume"] * wdr_df["Date"].apply(price_function)
        ), 2),
        "Total Withdrawal Revenue ($)": round(sum(
            wdr_df["Volume"] * wdr_df["Date"].apply(price_function)
        ), 2),
        "Total Storage Cost ($)": round(total_storage_cost, 2),
        "Final Inventory (MMBtu)": inventory,
        "Contract Value ($)": round(contract_value, 2)
    }
