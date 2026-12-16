# Airtel Care and Retention Desk

## Project Overview

This capstone project builds an end-to-end customer
care and retention analytics solution for a synthetic
telecom dataset.

The project focuses on data quality, relational
databases, statistical analysis, churn prediction,
and AI-powered customer support.

All subscriber records, tickets and policies used
in this project are synthetic.

## Project Objectives

- Ingest data from a paginated mock REST API.
- Audit, validate and clean subscriber records.
- Build a constrained SQLite database.
- Perform SQL queries and engine reconciliation.
- Analyse customer support performance.
- Predict customer churn using machine learning.
- Build a grounded AI customer support assistant.
- Create a risk-aware customer retention queue.

## Technologies Used

- Python
- Pandas
- NumPy
- SQLite
- DuckDB
- SciPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pytest
- Git and GitHub

## How to run

### Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_data.py
```

### Part A - Ingest, Validate and Clean

```bash
python part_a_ingest.py
python part_a_clean.py
python schema_check.py
```

## Part A - Ingest, Validate and Clean

### Data Ingestion

The mock REST API ingestion pipeline implements
pagination, authentication, retry handling,
exponential backoff and ticket deduplication.

### Data Cleaning Results

| Dataset | Raw records | Clean records |
|---|---:|---:|
| Subscribers | 2450 | 2388 |
| Support tickets | 3582 | 3568 |
| Monthly usage | 14400 | 14328 |

The cleaning pipeline removes duplicate records,
rejects invalid plan IDs, standardizes text,
handles missing values and removes orphan records.

Repeatability is checked using SHA-256 hashes
from two separate cleaning runs.

### A-1. Data Quality Findings

The audit identified 30 exact duplicate rows and
20 additional duplicate subscriber IDs, which
could distort churn rates by counting subscribers
multiple times. There were 90 missing tenure
values and 6 out-of-range tenure values, which
could weaken an important churn predictor.
Monthly charges contained 60 missing values and
8 non-positive values, which could distort the
relationship between pricing and customer churn.
These findings are recorded in
`outputs/audit_report.csv`.

### A-2. Imputation Trade-off

The imputation experiment compared three strategies
using 200 randomly hidden monthly charge values.

| Strategy | MAE (INR) |
|---|---:|
| Global mean | 194.38 |
| Global median | 187.15 |
| Plan median | 50.25 |

The plan-specific median was selected because it
produced the lowest mean absolute error and
accounted for differences in telecom plan pricing.

Using the global mean would increase the average
absolute error by INR 144.13 per subscriber, while
the global median would increase it by INR 136.90.

The global median could be preferable when plan
information is unavailable or when a plan has
too few valid observations.

Source: `outputs/imputation_experiment.csv`.

### Part A Output Files

- `outputs/ingest_report.json`
- `outputs/audit_report.csv`
- `outputs/validation_report.csv`
- `outputs/clean_log.json`
- `outputs/rejected_rows.csv`
- `outputs/imputation_experiment.csv`
- `data/clean/subscribers.csv`
- `data/clean/tickets.csv`
- `data/clean/monthly_usage.csv`

### Part B — Relational Layer and SQL

### Part B - Relational Layer and SQL

```bash
python build_db.py
python run_queries.py
cp outputs/sql_q09_features.csv outputs/subscriber_features.csv
```

## Part C - Statistical Evidence

Pending implementation.

## Part D - Churn Prediction

Pending implementation.

## Part E - AI Customer Support and Retention

Pending implementation.

## Trade-off Ledger

| Answer | Alternatives compared | Measured numbers and file | Choice | What it costs |
|---|---|---|---|---|
| A-2 | Global mean, global median, plan median | MAE: INR 194.38, 187.15, 50.25 (`outputs/imputation_experiment.csv`) | Plan median | Requires reliable plan IDs and sufficient valid observations per plan. |

## Decision Memo

To be completed after evaluating Parts A to E.

## Project Status

- [x] Part A - Ingest, Validate and Clean
- [ ] Part B - Relational Layer and SQL
- [ ] Part C - Statistical Evidence
- [ ] Part D - Churn Prediction
- [ ] Part E - AI Customer Support and Retention
