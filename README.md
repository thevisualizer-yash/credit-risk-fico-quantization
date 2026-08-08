# Credit Risk Modeling & FICO Quantization

A Python-based credit risk modeling project focused on **Probability of Default (PD) estimation, Expected Loss calculation, and data-driven FICO score quantization**.

The project combines classical machine learning with an optimization-based FICO bucketing approach to transform continuous credit scores into interpretable risk ratings.

## Overview

Credit risk modeling is used to estimate the likelihood that a borrower will default and quantify the potential financial loss associated with that risk.

This project implements three core components:

1. **Probability of Default (PD) Modeling**
2. **Expected Loss Estimation**
3. **Optimal FICO Score Bucketing**

The workflow uses borrower and loan-level features to train predictive models, estimate default probabilities, calculate expected loss, and create interpretable FICO-based risk ratings.

---

## Key Features

* Probability of Default (PD) estimation using **Logistic Regression**
* Decision Tree model as a benchmark PD model
* Train/test evaluation using **ROC-AUC**
* Feature standardization using `StandardScaler`
* Expected Loss calculation using:

```text
Expected Loss = PD × LGD × EAD
```

* FICO score quantization using **dynamic programming**
* Log-likelihood optimization for identifying optimal FICO bucket boundaries
* Data-driven risk rating assignment
* FICO bucket-level Probability of Default calculation
* Reusable Python functions for model inference and rating assignment

---

## Project Architecture

```text
Loan / Borrower Data
        │
        ▼
Data Preparation
        │
        ├───────────────┐
        ▼               ▼
Logistic Regression   Decision Tree
        │               │
        └───────┬───────┘
                ▼
        PD Estimation
                │
                ▼
       Expected Loss
       PD × LGD × EAD

FICO Scores
     │
     ▼
Sort by FICO
     │
     ▼
Calculate Bucket
Log-Likelihood
     │
     ▼
Dynamic Programming
     │
     ▼
Optimal FICO Buckets
     │
     ▼
Risk Rating Assignment
```

---

## 1. Probability of Default Modeling

The project implements two models for estimating borrower default probability:

### Logistic Regression

Logistic Regression is used as the baseline PD model.

The workflow includes:

* Train/test split
* Stratified sampling
* Feature standardization
* Logistic Regression training
* Probability prediction using `predict_proba`
* ROC-AUC evaluation

The model produces a probability estimate representing the likelihood of borrower default.

### Decision Tree

A Decision Tree is implemented as a benchmark model using constrained tree depth and minimum leaf size.

This provides a second modeling approach for comparing PD estimates against the logistic-regression baseline.

### Evaluation

Model discrimination is evaluated using **ROC-AUC**.

The implementation reports:

```text
Logistic Regression AUC
Decision Tree AUC
```

---

## 2. Expected Loss Modeling

The project extends PD estimation into expected credit loss estimation.

The calculation follows:

```text
Expected Loss = PD × LGD × EAD
```

Where:

* **PD** = Probability of Default
* **LGD** = Loss Given Default
* **EAD** = Exposure at Default

The implementation assumes a recovery rate of 10%, resulting in:

```text
LGD = 1 - Recovery Rate
LGD = 0.90
```

The `expected_loss()` function accepts borrower/loan features and exposure and returns:

* Probability of Default
* Loss Given Default
* Exposure at Default
* Expected Loss

This allows the model to move from classification-oriented risk estimation toward a financial loss estimate.

---

## 3. FICO Score Quantization

The project implements a data-driven approach to convert continuous FICO scores into discrete risk buckets.

Instead of relying on manually selected score ranges, the algorithm searches for bucket boundaries that maximize the overall log-likelihood of the default outcomes within each bucket.

### Method

The process consists of:

1. Sort observations by FICO score.
2. Calculate cumulative default statistics.
3. Evaluate the log-likelihood of candidate FICO intervals.
4. Use dynamic programming to identify the optimal bucket boundaries.
5. Construct a rating table from the resulting buckets.
6. Assign new FICO scores to their corresponding risk rating.

The implementation supports a configurable number of buckets.

Example:

```python
rating_table = build_rating_map(num_buckets=6)
```

The resulting rating table contains:

| Field    | Description                                    |
| -------- | ---------------------------------------------- |
| Rating   | Risk bucket identifier                         |
| FICO_Min | Minimum FICO score in the bucket               |
| FICO_Max | Maximum FICO score in the bucket               |
| PD       | Observed default probability within the bucket |
| Count    | Number of observations in the bucket           |

A new FICO score can then be mapped to its corresponding rating using:

```python
assign_rating(fico_score, rating_table)
```

---

## Technologies

### Programming

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-learn
* Logistic Regression
* Decision Tree
* StandardScaler
* ROC-AUC

### Quantitative / Risk Modeling

* Probability of Default (PD)
* Loss Given Default (LGD)
* Exposure at Default (EAD)
* Expected Loss
* FICO Score Bucketing
* Log-Likelihood Optimization
* Dynamic Programming

---

## Project Structure

```text
credit-risk-fico-quantization/
│
├── Task1.py
├── Task2.py
├── Task3.py
├── Task4.py
│
├── JPMC_Task 2_Example Answer.docx
├── JPMC_Task 3_Example Answer.docx
│
└── README.md
```

### Core Credit Risk Files

**Task3.py**

Implements:

* Logistic Regression PD model
* Decision Tree benchmark
* ROC-AUC evaluation
* Expected Loss calculation

**Task4.py**

Implements:

* FICO score sorting
* Cumulative default statistics
* Bucket log-likelihood calculation
* Dynamic programming optimization
* FICO risk-rating generation
* FICO-to-rating assignment

---

## Example: Expected Loss

```python
result = expected_loss(
    loan_features=sample_loan,
    exposure=100000,
    model="logistic"
)

print(result)
```

Example output structure:

```text
{
    "PD": ...,
    "LGD": 0.9,
    "EAD": 100000,
    "Expected Loss": ...
}
```

---

## Example: FICO Quantization

```python
rating_table = build_rating_map(num_buckets=6)

example_fico = 720
example_rating = assign_rating(
    example_fico,
    rating_table
)

print(example_fico, example_rating)
```

This maps a continuous FICO score to a data-derived risk rating based on the optimized bucket boundaries.

---

## Risk Modeling Workflow

```text
Borrower / Loan Features
          │
          ▼
   Data Preparation
          │
          ▼
   PD Model Training
          │
          ▼
  Default Probability
          │
          ▼
   ┌───────────────┐
   │ Expected Loss │
   └───────────────┘
          │
          ▼
   Risk Quantification


FICO Scores
     │
     ▼
Optimal Bucketing
     │
     ▼
Risk Ratings
     │
     ▼
Interpretable Credit Segmentation
```

---

## Why FICO Quantization?

FICO scores are continuous variables, but risk management systems often benefit from interpretable risk bands.

The dynamic-programming approach used in this project provides a systematic way to determine bucket boundaries from observed default behavior rather than relying only on manually chosen thresholds.

This makes the resulting ratings more directly connected to the historical relationship between FICO scores and default outcomes.

---

## Learning Outcomes

This project demonstrates practical experience with:

* Credit risk modeling
* Probability of Default estimation
* Supervised machine learning
* Logistic Regression
* Decision Tree modeling
* ROC-AUC evaluation
* Feature preprocessing
* Expected Loss calculation
* Financial risk metrics
* FICO score segmentation
* Optimization techniques
* Dynamic programming
* Statistical likelihood-based modeling
* Python-based quantitative analysis

---

## Project Context

This project was developed as part of a **JPMorgan Chase & Co. Quantitative Research virtual experience through Forage**, with the implementation extended into a structured Python-based credit risk modeling project.

The repository focuses on the credit-risk components involving **PD estimation, Expected Loss, and FICO score quantization**.

---

## Author

**Yash Dubey**

* GitHub: [thevisualizer-yash](https://github.com/thevisualizer-yash)
* LinkedIn: [Yash Dubey](https://www.linkedin.com/in/yash-dubey-46856b25/)
* Email: [yashdubey356ab@gmail.com](mailto:yashdubey356ab@gmail.com)
