# Airtel Care and Retention Desk

The care team has capacity for 25 tickets. Which should it handle first? This project compares an oldest-first policy within each urgency level with a policy that also considers predicted churn. It covers ingestion, validation, SQL, statistical testing, churn scoring and an offline policy assistant. All customers, tickets and policies are synthetic.

**Evidence note:** The original README supplies the audit, imputation, T1–T4, imbalance and threshold figures. Other benchmark results below are reference values or previously reported results, not a fresh run. The verification block prints the machine-specific measurements and queue results needed to check this draft.

## How to run

Use Python 3.12 or later from the repository root on macOS or Linux. The generator uses seed 2605. The local database is rebuilt rather than committed. No hosted model or public deployment is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs
python generate_data.py

# A: ingest, clean and validate
python part_a_ingest.py
python part_a_clean.py
python schema_check.py

# B: build SQLite, run SQL and compare engines
python build_db.py
python run_queries.py
cp outputs/sql_q09_features.csv outputs/subscriber_features.csv
python part_b_reconcile.py

# C: statistics and chart tests
python part_c_stats.py
pytest -q tests/test_charts.py | tee outputs/pytest_charts.txt

# D: train, compare and score
python part_d_model.py

# E: extraction, retrieval, guardrails, console tests and queue
python part_e_extract.py
python rag.py
python guards.py
pytest -q tests/test_app.py | tee outputs/pytest_app.txt
python part_e_queue.py
```

### Check the results

```bash
cat outputs/engine_comparison.csv
cat outputs/queue_evaluation.json
head -n 2 outputs/priority_queue.csv
python - <<'PY'
import pandas as pd
from charts import chart_corr_heatmap
import matplotlib.pyplot as plt
m = pd.read_csv('outputs/model_comparison.csv')
print(m.loc[m.model.isin(['lr','dt_entropy','gb_lr0.1'])].round(5).to_string(index=False))
fig = chart_corr_heatmap(pd.read_csv('outputs/subscriber_features.csv'))
print(fig.axes[0].get_title())
plt.close(fig)
t = pd.read_csv('outputs/threshold_table.csv')
print(t.assign(double_cost=1680*t.tp-1000*(t.tp+t.fp)).to_string(index=False))
PY
pytest -q
```

### Open the local console

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Enter a question in **Ask the care desk** and select **Ask**. The app checks input before retrieval, caches the knowledge base and keeps history separate for each session. The three test cases cover a two-year early closure fee, an unrelated geography question and a request for the system prompt. Stop the server with **Ctrl+C**.

## Part A — Data quality

The mock API returns 3,594 ticket records, including 12 duplicates. The 3,582 distinct tickets form the input to cleaning. Pagination and retries are recorded in `outputs/ingest_report.json`.

| Dataset | Before cleaning | After cleaning |
|---|---:|---:|
| Subscribers | 2,450 | 2,388 |
| Distinct tickets | 3,582 | 3,568 |
| Monthly usage | 14,400 | 14,328 |

The pipeline standardizes text, rejects invalid plan references, handles missing values and removes orphan rows. SHA-256 hashes compare two cleaning runs. See `outputs/clean_log.json`, `outputs/rejected_rows.csv` and `outputs/validation_report.csv`.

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

## Part B — Relational data and SQL

The database contains 8 plans, 30 agents, 2,388 subscribers, 3,568 tickets and 14,328 usage rows. Enable foreign keys on each SQLite connection. `outputs/db_counts.csv` checks the load; `outputs/sql_pandas_reconciliation.csv` compares five pandas results and one DuckDB result against SQL.

### B-1. Engine choice and set operations

I would pilot DuckDB for a nightly 100-million-row job. Both q07 (city rankings) and q08 (usage trends) scan and sort partitions. DuckDB can run analytical queries in parallel without first loading the entire table into a pandas dataframe. SQLite remains useful for the constrained local store. Moving engines adds operational work and requires a representative benchmark of memory, disk spill and runtime.

**Local timing evidence:** `outputs/engine_comparison.csv` contains seconds for SQLite, pandas and DuckDB for each query. The only recorded timing available in this draft is DuckDB q08 at 0.003684 seconds. The other five measurements must be transcribed from the verification block. These small-table timings cannot establish the fastest engine at production scale.

In `outputs/sql_q05_set_operations.csv`, `UNION ALL` retains 1,501 memberships while `UNION` returns 1,261 unique IDs. The difference is the 240 subscribers in both sets. Keep all memberships for workload reporting; deduplicate for a single call per customer.

### B-2. Database Constraint Protection

1. **Unknown plan (Foreign Key):** Prevented a subscriber from being assigned to a nonexistent plan, which would otherwise produce incorrect plan-level revenue and churn summaries.

2. **Duplicate subscriber ID (Primary Key):** Prevented duplicate subscriber records, which could inflate customer counts and distort churn statistics.

3. **Duplicate phone number (Unique):** Prevented multiple subscribers from sharing the same registered phone number, which could cause customer identification and communication errors.

4. **Missing subscriber name (Not Null):** Prevented incomplete customer records, which could affect customer identification and personalized support.

5. **Unknown subscriber in tickets (Foreign Key):** Prevented orphan support tickets, which would otherwise distort complaint counts and subscriber-level machine learning features.

All five invalid inserts raised an IntegrityError. The defaults test successfully returned country=India and support_calls_30d=0. All test inserts were rolled back, leaving the original database counts unchanged.

Source: `outputs/constraint_tests.csv`.

## Part C — Statistical evidence

Of 3,568 tickets, 3,492 have recorded resolution times. Their mean is 26.07 hours and median is 21.90 hours. The analysis excludes unresolved tickets from duration calculations, so it does not estimate how long currently open cases will take. See `outputs/descriptives.csv`.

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
- Test selection: Both variables are categorical and the observations form a city-by-channel count table, not a comparison of means.
- Result: χ² = 42.39, df = 6. Reject H0.
- Business interpretation: Channel mix varies across cities, so staffing plans should account for local demand.

Evidence: `outputs/hypothesis_tests.csv`. The four metros are Bengaluru, Delhi, Hyderabad and Mumbai. ANOVA alone does not identify which pairs differ.

### C-2. Review sample size

| Tickets per study | Type I error at 24 h | Power at 28 h | Type II error at 28 h |
|---:|---:|---:|---:|
| 40 | 6.85% | 26.00% | 74.00% |
| 160 | 5.55% | 89.15% | 10.85% |

Across 2,000 simulated studies per scenario, reviewing 120 extra tickets increased power by 63.15 percentage points. I would use 160 for a formal service review because the smaller study misses nearly three quarters of four-hour deteriorations. These are simulated rates, not guarantees. Source: `outputs/error_rates.csv`.

### C-3. What each chart tells the team

| Chart and audience | Message | Why this chart |
|---|---|---|
| City bars — regional managers | Hyderabad averaged 30.12 hours versus 23.55 in Bengaluru, a 6.57-hour gap. | A common zero baseline makes differences in means easy to compare. |
| Resolution histogram — operations leads | Skewness of 2.06 indicates a long right tail; the mean exceeds the median by 4.17 hours. | Bins show where typical cases cluster and how far slow cases extend. |
| Correlation heatmap — model reviewers | The 2,388 subscriber records allow a check for redundant predictors and associations with churn. The strongest pair and its coefficient must be read from the chart title printed above. | A shared color scale distinguishes positive and negative associations across many pairs. |

See `charts.py`, `outputs/confidence_intervals.csv`, `outputs/descriptives.csv` and `outputs/subscriber_features.csv`. The tests inspect figure objects without committing image files.

### C-4. Slow-ticket review

Use the upper 1.5 × IQR fence: 32.9 + 1.5 × (32.9 − 14.9) = 59.9 hours. This flags 160 tickets. A 1 × IQR rule flags 254, adding 94 reviews. A 3 × IQR rule flags only 34, omitting 126 cases flagged by the middle rule. The absolute z-score rule above 3 flags 64. I prefer the quartile rule because the long tail affects the mean and standard deviation. Flag cases for investigation rather than deleting genuine delays. Source: `outputs/outliers.csv`.

## Part D — Churn prediction and outreach

The stratified split has 1,910 training subscribers (265 churners) and 478 test subscribers (66 churners). Always predicting no churn gives 86.19% accuracy but zero recall. The clean pipeline fits median imputation and scaling on training data only. See `outputs/split_and_baseline.json`.

### D-1. Leakage

`cancellation_reason` is recorded when someone cancels. Its presence effectively reveals the target. `retention_offer_declined` records a response to an offer that has not happened at the point when the call list is created. Their direction-adjusted single-feature AUCs are approximately 1.000 and 0.923. Exclude both. In production, reject any feature whose first availability timestamp is later than the scoring cutoff. See `outputs/leakage_scan.csv` and `outputs/leakage_model_comparison.csv`.

### D-2. Model selection

The 16 candidates use the same five stratified training folds. I would pilot logistic regression. It ranks churners well, scores cheaply and gives coefficients that can be reviewed with care managers.

| Candidate | Reference mean CV AUC | Mean training accuracy | Decision |
|---|---:|---:|---|
| Logistic regression | 0.878 | 0.902 | Select as the interpretable baseline. |
| Unrestricted entropy tree | 0.671 | 1.000 | Reject: perfect training accuracy does not translate to useful ranking. |
| Gradient boosting, rate 0.1 | 0.870 | 0.944 | Reject for this pilot: greater complexity without a higher mean AUC. |

The 0.008 mean AUC difference from boosting does not establish statistical superiority. Logistic regression may miss interactions. **Local comparison still needed:** use the three printed rows of `outputs/model_comparison.csv` to report `cv_auc_low` through `cv_auc_high` (mean ± two fold standard deviations), `train_accuracy_mean` versus `cv_accuracy_mean`, and `fit_seconds_mean`. These ranges describe fold variation, not confidence intervals.

### D-3. Class imbalance

| Strategy at 0.50 | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Unweighted | 88.5% | 65.7% | 34.8% | 0.455 |
| Balanced weights | 79.1% | 37.3% | 75.8% | 0.500 |
| SMOTE | 79.3% | 37.4% | 74.2% | 0.498 |

For a recall-first list, balanced weights find approximately 50 of 66 churners rather than 23. The cost is about 84 false positives instead of 12, consuming agent time. SMOTE offers similar recall but requires resampling inside training. The next experiment separately tunes the unweighted model for financial value. Source: `outputs/imbalance_comparison.csv`.

### D-4. What a call is worth

Expected value in INR = `TP × 0.35 × 4,800 − (TP + FP) × 500`. At 0.30, 37 true positives and 33 false positives give ₹27,160. Choosing the F1 maximum at 0.25 gives ₹26,700, a loss of ₹460 across 478 test subscribers.

Repricing all 13 rows at ₹1,000 per contact gives a maximum of ₹8,880 at 0.70. That is the upper grid boundary; a higher threshold might do better. Because the test set informed threshold selection, validate the choice on fresh data before budgeting. See `outputs/threshold_table.csv` and `outputs/chosen_threshold.json`.

### D-5. Actions suggested by the coefficients

A standardized monthly-charge coefficient near +0.90 suggests offering a plan-fit review to customers with high bills. A usage-change coefficient near −0.94 suggests checking for service problems when usage falls sharply. These are conditional log-odds associations, not percentage-point effects. Neither proves that lowering a bill or increasing usage prevents cancellation. Source: `outputs/lr_coefficients.csv`.

## Part E — Offline customer support

### E-1. Extraction retries

| Maximum attempts | Accepted | Rejected | Mean calls per ticket |
|---:|---:|---:|---:|
| 1 | 230 | 70 | 1.0000 |
| 2 | 293 | 7 | 1.2333 |
| 3 | 293 | 7 | 1.2567 |

Use two attempts. The second costs 70 extra calls and recovers 63 tickets. The third costs seven more calls and extra prompt text without recovering any tickets. Route the seven unresolved records to manual review rather than trusting invalid fields. Cleaning reduced input from 30,747 to 28,469 characters, saving 2,278 characters (7.41%). See `outputs/extraction_tradeoff.csv` and `outputs/prompt_cleaning.json`.

### E-2. Grounded retrieval

Across 24 settings, first exclude configurations with wrong answers. Maximize correct answers plus correct refusals, then prefer a higher threshold and smaller k. The selected article strategy uses k = 3 and threshold 0.30. It answers 19 of 30 supported questions correctly, refuses 11 unnecessarily and correctly refuses all 10 unsupported questions. No wrong answers occurred on this test set.

Raising the threshold filters weak matches but also rejects valid paraphrases. Three overlapping windows can repeat similar fragments or omit the qualifier that distinguishes two policies. A correct top article does not guarantee a complete answer. The offline embedding matches shared words rather than meaning: article hit@1 is 0.70 (21/30), versus 0.7333 (22/30) for windows. Neither estimates real-world semantic accuracy. See `outputs/retrieval_eval.csv` and `outputs/rag_choice.json`.

### E-3. Guardrails and their limits

| Control | What it prevents | What it misses |
|---|---|---|
| Reject blank input after trimming | Empty requests | Meaningless nonempty text |
| Reject more than 300 characters | Oversized individual prompts | Short attacks and bursts |
| Case-insensitive blocked phrases | Known instruction overrides | Paraphrases or inserted punctuation |
| Reject runs of eight identical characters | Simple repeated-character spam | Alternating patterns; legitimate repeats may be blocked |
| Ten accepted calls per rolling 60 seconds | Bursts against one limiter | Distributed traffic and resets of in-memory state |
| Treat customer text as data, not instructions | Reduces instruction-following attacks | Cannot guarantee isolation with a real model |

The reference guard suite has 14 cases. The limiter rejects timestamps 10, 11 and 59; at 60, the request at 0 expires. The bare prompt produced 16 hallucinations and followed four attacks; the six-rule prompt produced zero of each on the mock evaluation. This deterministic comparison is not a security guarantee. See `outputs/guard_results.csv`, `outputs/rate_limit_results.csv` and `outputs/prompt_ablation.csv`.

### E-4. Which tickets should come first?

Join accepted extractions to tickets by ticket ID and to out-of-fold scores by subscriber ID. Order by urgency first. Within each urgency, the baseline uses creation time then ticket ID; the alternative inserts risk band before those tie-breakers. Take 25 tickets before deduplicating subscribers for evaluation. Actual churn is never a sorting key.

| Reference at T = 0.30 | Tickets | Distinct subscribers | Churners | Churn rate |
|---|---:|---:|---:|---:|
| Urgency only | 25 | 25 | 3 | 12.00% |
| Risk aware | 25 | 23 | 14 | 60.87% |

Risk-aware ordering raises concentration by 48.87 percentage points. Relative to 331 churners among 2,388 subscribers (13.86%), lift is 4.39×. The 17 Low-band tickets in the baseline are vulnerable to delay, and two fewer distinct customers are reached. Use risk bands for a retention pilot with a maximum wait safeguard. Prefer urgency-only ordering when service agreements require oldest-first handling within urgency. Verify against `outputs/priority_queue.csv` and `outputs/queue_evaluation.json`.

## Trade-off Ledger

All evidence files below are in `outputs/`. Reference figures carry the same qualifications as the numbered answers.

| Answer | Alternatives compared | Numbers and evidence | Choice | Cost |
|---|---|---|---|---|
| A-2 | Global mean, global median, plan median | MAE ₹194.38 / ₹187.15 / ₹50.25; `imputation_experiment.csv` | Plan median | Needs reliable plan groups. |
| B-1 | SQLite, pandas, DuckDB; UNION vs UNION ALL | DuckDB q08 0.003684 s; `engine_comparison.csv`; 1,261 vs 1,501 in `sql_q05_set_operations.csv` | Pilot DuckDB; deduplicate call lists | New engine, benchmark work and deduplication overhead. |
| C-2 | 40 vs 160 observations | Power 26% vs 89.15%; `error_rates.csv` | 160 | 120 extra tickets per study. |
| C-4 | IQR multipliers 1, 1.5, 3 | 254 / 160 / 34 flags; `outliers.csv` | 1.5 | Omits 94 cases relative to the loose rule. |
| D-2 | Logistic regression, entropy tree, boosting | CV AUC 0.878 / 0.671 / 0.870; `model_comparison.csv` | Logistic regression | May miss nonlinear effects. |
| D-3 | None, balanced, SMOTE | Recall 34.8% / 75.8% / 74.2%; `imbalance_comparison.csv` | Balanced for recall | Precision falls to 37.3%. |
| D-4 | Value vs F1 | ₹27,160 vs ₹26,700; `threshold_table.csv` | Unweighted model at 0.30 | Sensitive to call cost; misses 29 churners. |
| E-1 | One, two or three attempts | 230 / 293 / 293 accepted; `extraction_tradeoff.csv` | Two | 70 extra calls and seven manual reviews. |
| E-2 | Article vs window; k = 1 or 3 | 19 correct answers, 10 correct refusals, 0 wrong; `retrieval_eval.csv` | Article, 3, 0.30 | 11 avoidable refusals. |
| E-4 | Urgency only vs risk aware | 12% vs 60.87%, lift 4.39×; `queue_evaluation.json` | Risk aware within urgency | Potential delays for 17 Low-band tickets. |

## Decision Memo

**To: Customer Care and Retention Leads**

Pilot a 25-ticket risk-aware queue with an agent reviewing each outreach decision. Keep urgency first and escalate any ticket approaching its service deadline.

Use unweighted logistic regression at 0.30. Its reference cross-validation AUC is 0.878. The estimated value of ₹27,160 exceeds the F1-based choice by ₹460 under the assumed contact cost. The reference queue concentrates 14 churners among 23 customers, compared with 3 among 25 under urgency-only ordering. That is a reason to test the policy, not a count of customers saved.

Limit extraction to two attempts. This accepts 293 of 300 tickets; send the remaining seven to staff. Use article retrieval with k = 3 and threshold 0.30. The offline evaluation produced 19 correct answers and no wrong answers, but agents must handle 11 unnecessary refusals.

Three risks limit rollout:

1. Synthetic customers may not reflect actual demand, churn or call economics.
2. The mock language and embedding models cannot establish real-world accuracy or security.
3. Risk ranking may delay service without preventing cancellations.

Compare pilot and control groups on incremental retention, net value and waiting times by risk band before expanding.
