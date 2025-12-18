# ----------------------------------------
# Credit Risk Model: PD & Expected Loss
# ----------------------------------------

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

# ----------------------------------------
# 1. Load Data
# ----------------------------------------

df = pd.read_csv("/mnt/data/Task 3 and 4_Loan_Data.csv")

# Assume:
# - 'Default' is target (1 = default, 0 = no default)
# - All other columns are borrower / loan features

y = df["Default"]
X = df.drop(columns=["Default"])

# ----------------------------------------
# 2. Train / Test Split
# ----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ----------------------------------------
# 3. Logistic Regression (Baseline PD Model)
# ----------------------------------------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train_scaled, y_train)

logistic_pd_test = logistic_model.predict_proba(X_test_scaled)[:, 1]
logistic_auc = roc_auc_score(y_test, logistic_pd_test)

# ----------------------------------------
# 4. Decision Tree (Benchmark Model)
# ----------------------------------------

tree_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=50,
    random_state=42
)

tree_model.fit(X_train, y_train)
tree_pd_test = tree_model.predict_proba(X_test)[:, 1]
tree_auc = roc_auc_score(y_test, tree_pd_test)

print("Logistic Regression AUC:", round(logistic_auc, 3))
print("Decision Tree AUC:", round(tree_auc, 3))

# ----------------------------------------
# 5. Expected Loss Function
# ----------------------------------------

RECOVERY_RATE = 0.10
LGD = 1 - RECOVERY_RATE  # Loss Given Default = 90%


def expected_loss(loan_features, exposure, model="logistic"):
    """
    Computes Expected Loss for a loan.

    Parameters
    ----------
    loan_features : dict
        Borrower / loan features
    exposure : float
        Exposure at Default (EAD)
    model : str
        'logistic' or 'tree'

    Returns
    -------
    dict
        PD and Expected Loss
    """

    X_new = pd.DataFrame([loan_features])

    if model == "logistic":
        X_scaled = scaler.transform(X_new)
        pd_estimate = logistic_model.predict_proba(X_scaled)[0, 1]
    elif model == "tree":
        pd_estimate = tree_model.predict_proba(X_new)[0, 1]
    else:
        raise ValueError("Model must be 'logistic' or 'tree'")

    el = pd_estimate * LGD * exposure

    return {
        "PD": round(pd_estimate, 4),
        "LGD": LGD,
        "EAD": exposure,
        "Expected Loss": round(el, 2)
    }

# ----------------------------------------
# 6. Example Test
# ----------------------------------------

sample_loan = {
    "Income": 75000,
    "Total_Loans": 20000,
    "Credit_Score": 680,
    "Loan_Tenure": 36
}

result = expected_loss(
    loan_features=sample_loan,
    exposure=100000,
    model="logistic"
)

print(result)
