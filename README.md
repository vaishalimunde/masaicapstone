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

### Part B - Relational Layer and SQL

```bash
python build_db.py
python run_queries.py
cp outputs/sql_q09_features.csv outputs/subscriber_features.csv
python part_b_reconcile.py
```
### B-2. Database Constraint Protection

1. **Unknown plan (Foreign Key):** Prevented a subscriber from being assigned to a nonexistent plan, which would otherwise produce incorrect plan-level revenue and churn summaries.

2. **Duplicate subscriber ID (Primary Key):** Prevented duplicate subscriber records, which could inflate customer counts and distort churn statistics.

3. **Duplicate phone number (Unique):** Prevented multiple subscribers from sharing the same registered phone number, which could cause customer identification and communication errors.

4. **Missing subscriber name (Not Null):** Prevented incomplete customer records, which could affect customer identification and personalized support.

5. **Unknown subscriber in tickets (Foreign Key):** Prevented orphan support tickets, which would otherwise distort complaint counts and subscriber-level machine learning features.

All five invalid inserts raised an IntegrityError. The defaults test successfully returned country=India and support_calls_30d=0. All test inserts were rolled back, leaving the original database counts unchanged.

Source: `outputs/constraint_tests.csv`.

## Part C - Statistical Evidence

### How to run

```bash
python part_c_stats.py
pytest -q tests/test_charts.py | tee outputs/pytest_charts.txt
```

### C-1. Hypothesis Testing

All five hypothesis tests were conducted at a significance level of 0.05.

**T1 — One-sample t-test**

- H0: Mean ticket resolution time equals 24 hours.
- H1: Mean ticket resolution time differs from 24 hours.
- Test selection: One population mean is compared against a fixed target.
- Result: t = 7.30, df = 3491. Reject H0.
- Business interpretation: Average ticket resolution time is significantly higher than the 24-hour target.

**T2 — Independent two-sample t-test**

- H0: Weekday and weekend mean resolution times are equal.
- H1: Weekday and weekend mean resolution times differ.
- Test selection: The two groups contain different tickets rather than paired observations.
- Result: t = -1.34, df = 3490. Fail to reject H0.
- Business interpretation: There is insufficient evidence of a difference between weekday and weekend resolution times.

**T3 — Paired t-test**

- H0: The mean difference between agent resolution hours before and after the intervention is zero.
- H1: The mean difference is not zero.
- Test selection: Before and after measurements belong to the same 30 agents.
- Result: t = 4.82, df = 29. Reject H0.
- Business interpretation: Agents' resolution times decreased significantly after the intervention.

**T4 — One-way ANOVA**

- H0: All four metro cities have equal mean resolution times.
- H1: At least one city has a different mean resolution time.
- Test selection: ANOVA compares means across more than two groups.
- Result: F = 12.38, between-groups df = 3. Reject H0.
- Business interpretation: Average resolution times differ across metro cities, warranting further investigation.

**T5 — Chi-square test of independence**

- H0: Support channel and city are independent.
- H1: Support channel and city are associated.
- Test selection: Both variables are categorical and are represented in

## Part D — Churn Model, Leakage Check and Outreach Threshold

### D-1. Data Leakage Detection

### D-2. Trade-off: Machine Learning Model Selection

## Part E - AI Customer Support and Retention

Pending implementation.

## Trade-off Ledger

| Answer | Alternatives compared | Measured numbers and file | Choice | What it costs |
|---|---|---|---|---|
| A-2 | Global mean, global median, plan median | MAE: INR 194.38, 187.15, 50.25 (`outputs/imputation_experiment.csv`) | Plan median | Requires reliable plan IDs and sufficient valid observations per plan. |

| D-2: Logistic Regression vs Decision Tree vs Gradient Boosting | Actual AUC means, two-standard-deviation ranges, accuracy gaps and fit times (`outputs/model_comparison.csv`) | Logistic Regression | May miss nonlinear relationships and complex feature interactions |

| D-3: No correction vs balanced class weights vs SMOTE | Recall: 34.8%, 75.8%, 74.2%; accuracy: 88.5%, 79.1%, 79.3% (`outputs/imbalance_comparison.csv`) | Balanced class weights | Lower precision and accuracy, more false positives and increased outreach workload |

### D-4. Trade-off: Cost-Based Outreach Threshold
| D-4: Net-value optimal vs F1-optimal threshold | T=0.30: INR 27,160; T=0.25: INR 26,700; difference INR 460; doubled contact cost: T=0.70, INR 8,880 (`outputs/threshold_table.csv`, `outputs/chosen_threshold.json`) | Net-value optimal threshold 0.30 | May miss additional churners; depends on assumed contact cost, retention rate and customer value |

### D-5. Logistic Regression Coefficients and Business Actions
### Part D — Churn Model and Outreach Threshold

Run:

    python part_d_model.py

This performs the train-test split, leakage detection,
16-model comparison, class imbalance analysis,
cost-based threshold optimization, coefficient extraction
and out-of-fold churn scoring.
### Part E1 — Validated Ticket Extraction

Run:

    python part_e_extract.py

This reads the first 300 cleaned tickets in ticket ID
order, validates JSON responses, compares retry limits
of one, two and three attempts, and calculates extraction
quality and prompt-cleaning savings.

The extraction runs offline using the provided mock_llm.py.

### E-2. Trade-off: Grounded Retrieval and Configuration Selection
### Part E2 — Grounded Retrieval and RAG
### Part E3 — Guardrails and Rate Limiting

Run:

    python guards.py

This validates customer input against empty messages,
excessive length, prohibited prompt injection phrases
and repeated characters.

It also evaluates a sliding-window rate limiter allowing
a maximum of 10 accepted requests within 60 seconds.

Generated files:

- outputs/guard_results.csv
- outputs/rate_limit_results.csv
Run:

    python rag.py

This creates article and overlapping-window chunks,
generates 256-dimensional embeddings, evaluates 24
retrieval configurations, selects the best configuration
with zero wrong answers and compares bare and six-rule
prompts.

Generated files:

- outputs/retrieval_eval.csv
- outputs/rag_choice.json
- outputs/prompt_ablation.csv

### Part E4 — Streamlit Care Console

Prerequisites:

- Generate the synthetic datasets.
- Complete the E2 retrieval evaluation.
- Generate outputs/rag_choice.json.
- Implement the E3 input guard.

Run the application locally:

    python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

The application validates customer questions using
the input guard and retrieves policy information using
the selected RAG configuration.

The knowledge-base embeddings are cached using
st.cache_resource. Each session stores its own
question and outcome history in st.session_state.

The application uses the supplied offline mock
language model and requires no API key or deployment.

Stop the application using Control + C.

Run automated application tests:

    pytest -q tests/test_app.py | tee outputs/pytest_app.txt

Generated test report:

- outputs/pytest_app.txt
