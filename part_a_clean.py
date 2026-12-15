
import pandas as pd
from pathlib import Path


DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)


def missing_mask(series):
    """Identify empty values and missing-value placeholders."""
    return series.str.strip().isin(["", "NA", "null", "None"])


def audit_subscribers():
    # Read raw data without automatically replacing missing values
    df = pd.read_csv(
        DATA_DIR / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        DATA_DIR / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    # Remove exact duplicates temporarily for key duplicate checking
    after_exact = df.drop_duplicates(keep="first")

    # Convert numeric columns for validation
    tenure = pd.to_numeric(
        df["tenure_months"],
        errors="coerce"
    )

    charges = pd.to_numeric(
        df["monthly_charges_inr"],
        errors="coerce"
    )

    total = pd.to_numeric(
        df["total_billed_inr"],
        errors="coerce"
    )

    # Identify valid tenure and charges
    valid_tenure = tenure.between(1, 72)
    valid_charges = charges > 0

    # Compare actual and expected billing amounts
    expected_total = tenure * charges

    billing_mismatch = (
        valid_tenure
        & valid_charges
        & (total != expected_total)
    )

    # Validate signup dates
    signup_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    # Validate plan IDs
    known_plans = set(plans["plan_id"])

    unknown_plan = (
        ~missing_mask(df["plan_id"])
        & ~df["plan_id"].isin(known_plans)
    )

    # Calculate all 14 required audit checks
    checks = [
        ("rows", len(df)),

        ("exact_duplicate_rows",
         df.duplicated().sum()),

        ("key_duplicate_rows_after_exact",
         after_exact.duplicated(
             subset=["subscriber_id"]
         ).sum()),

        ("missing_tenure_months",
         missing_mask(df["tenure_months"]).sum()),

        ("missing_monthly_charges_inr",
         missing_mask(df["monthly_charges_inr"]).sum()),

        ("missing_support_calls_30d",
         missing_mask(df["support_calls_30d"]).sum()),

        ("missing_plan_id",
         missing_mask(df["plan_id"]).sum()),

        ("contract_distinct_raw",
         df["contract"].nunique()),

        ("city_distinct_raw",
         df["city"].nunique()),

        ("tenure_out_of_range",
         ((tenure < 1) | (tenure > 72)).sum()),

        ("monthly_charges_not_positive",
         (charges <= 0).sum()),

        ("billing_total_mismatch",
         billing_mismatch.sum()),

        ("unparseable_signup_date",
         signup_dates.isna().sum()),

        ("unknown_plan_id",
         unknown_plan.sum())
    ]

    # Create audit report
    report = pd.DataFrame(
        checks,
        columns=["check", "value"]
    )

    # Export calculated results
    report.to_csv(
        OUTPUT_DIR / "audit_report.csv",
        index=False
    )

    print("\nSUBSCRIBER DATA AUDIT")
    print("=" * 55)
    print(report.to_string(index=False))
    print("=" * 55)
    print("\nAudit report saved: outputs/audit_report.csv")

    return report


# if __name__ == "__main__":
#     audit_subscribers()



import json
import hashlib

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


CLEAN_DIR = DATA_DIR / "clean"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]


def clean_subscribers(raw, plans):
    df = raw.copy()
    log = {}
    rejected = []

    # 1. Remove unnecessary whitespace
    for column in df.columns:
        df[column] = (
            df[column]
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # 2. Normalize missing values
    for column in df.columns:
        if column != "cancellation_reason":
            df[column] = df[column].replace(
                ["", "NA", "null", "None"],
                pd.NA
            )

    # 3. Standardize text values
    df["name"] = df["name"].str.title()

    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace("mnth-to-month", "month-to-month")
    )

    df["city"] = df["city"].str.title()

    # 4. Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates(keep="first").copy()

    log["exact_duplicates_dropped"] = before - len(df)

    # Keep the latest subscriber record
    before = len(df)

    df = (
        df.sort_values(
            "last_updated",
            kind="stable"
        )
        .drop_duplicates(
            subset=["subscriber_id"],
            keep="last"
        )
        .copy()
    )

    log["stale_key_duplicates_dropped"] = before - len(df)

    # 5. Reject invalid plan IDs
    valid_plans = set(plans["plan_id"])

    invalid_plan = ~df["plan_id"].isin(valid_plans)

    for _, row in df.loc[invalid_plan].iterrows():
        reason = (
            "missing_plan_id"
            if pd.isna(row["plan_id"])
            else "unknown_plan_id"
        )

        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": reason
        })

    log["rejected_subscribers"] = int(invalid_plan.sum())

    df = df.loc[~invalid_plan].copy()

    # 6. Convert numeric columns
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = float("nan")

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = float("nan")

    # 7. Record which values need imputation
    impute_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d"
    ]

    for column in impute_columns:
        df[f"{column}_imputed"] = df[column].isna()

        log[f"imputed_{column}"] = int(
            df[column].isna().sum()
        )

    # Global median for tenure and support calls
    for column in [
        "tenure_months",
        "support_calls_30d"
    ]:
        df[column] = df[column].fillna(
            df[column].median()
        )

    # Plan-specific median for monthly charges
    plan_medians = df.groupby("plan_id")[
        "monthly_charges_inr"
    ].transform("median")

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"]
        .fillna(plan_medians)
    )

    # 8. Validate signup dates
    dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = dates.isna()

    df["signup_date"] = (
        dates.dt.strftime("%Y-%m-%d")
        .fillna("")
    )

    log["signup_date_invalid_flagged"] = int(
        df["signup_date_invalid"].sum()
    )

    # 9. Flag billing mismatches
    expected_total = (
        df["tenure_months"]
        * df["monthly_charges_inr"]
    )

    df["billing_mismatch"] = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
        & df["total_billed_inr"].ne(expected_total)
    )

    log["billing_mismatch_flagged"] = int(
        df["billing_mismatch"].sum()
    )

    # 10. Write integer columns as integers
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in integer_columns:
        df[column] = df[column].astype(int)

    df = (
        df[CLEAN_COLUMNS]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    log["subscribers_out"] = len(df)

    return df, rejected, log


def clean_tickets(rows, subscriber_ids):
    df = pd.DataFrame(rows).copy()

    orphan = ~df["subscriber_id"].isin(subscriber_ids)

    rejected = [
        {
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        }
        for _, row in df.loc[orphan].iterrows()
    ]

    df = df.loc[~orphan].copy()

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce"
    )

    df = (
        df.sort_values("ticket_id")
        .reset_index(drop=True)
    )

    return df, rejected


def clean_usage(raw, subscriber_ids):
    df = raw.copy()

    orphan = ~df["subscriber_id"].isin(subscriber_ids)

    rejected = [
        {
            "entity": "monthly_usage",
            "record_id": (
                f"{row['subscriber_id']}|{row['month']}"
            ),
            "reason": "orphan_subscriber"
        }
        for _, row in df.loc[orphan].iterrows()
    ]

    df = df.loc[~orphan].copy()

    df = (
        df.sort_values(["subscriber_id", "month"])
        .reset_index(drop=True)
    )

    return df, rejected


def run_cleaning():
    raw = pd.read_csv(
        DATA_DIR / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        DATA_DIR / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    usage = pd.read_csv(
        DATA_DIR / "monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    subscribers, rejected, log = clean_subscribers(
        raw,
        plans
    )

    subscriber_ids = set(
        subscribers["subscriber_id"]
    )

    # Fetch tickets through Task 2
    rows, _ = fetch_all(
        MockTicketAPI(),
        per_page=50,
        sleep=lambda seconds: None
    )

    tickets, rejected_tickets = clean_tickets(
        rows,
        subscriber_ids
    )

    monthly_usage, rejected_usage = clean_usage(
        usage,
        subscriber_ids
    )

    rejected.extend(rejected_tickets)
    rejected.extend(rejected_usage)

    # Export all three clean datasets
    subscribers.to_csv(
        CLEAN_DIR / "subscribers.csv",
        index=False
    )

    tickets.to_csv(
        CLEAN_DIR / "tickets.csv",
        index=False
    )

    monthly_usage.to_csv(
        CLEAN_DIR / "monthly_usage.csv",
        index=False
    )

    pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"]
    ).to_csv(
        OUTPUT_DIR / "rejected_rows.csv",
        index=False
    )

    log["tickets_out"] = len(tickets)
    log["usage_rows_out"] = len(monthly_usage)
    log["rejected_tickets"] = len(rejected_tickets)
    log["rejected_usage_rows"] = len(rejected_usage)

    return log


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():
    # Generate the raw data audit
    audit_subscribers()

    # First full cleaning run
    log = run_cleaning()

    hash1 = file_hash(
        CLEAN_DIR / "subscribers.csv"
    )

    # Second full cleaning run
    run_cleaning()

    hash2 = file_hash(
        CLEAN_DIR / "subscribers.csv"
    )

    log["sha256_run1"] = hash1
    log["sha256_run2"] = hash2

    # Verify repeatability
    assert hash1 == hash2, "Cleaning is not repeatable"

    with open(
        OUTPUT_DIR / "clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(log, file, indent=4)

    print("\nDATA CLEANING REPORT")
    print("=" * 55)
    print(json.dumps(log, indent=4))
    print("\nSHA-256 repeatability check: PASSED")


# if __name__ == "__main__":
#     main()


import random


def imputation_experiment():
    # Read cleaned subscriber data
    df = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    # Select subscribers with original valid charges
    eligible = df.loc[
        df["monthly_charges_inr_imputed"]
        .astype(str).str.lower().eq("false")
    ].copy()

    eligible = (
        eligible.sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    # Select 200 records reproducibly
    rng = random.Random(7)

    selected = rng.sample(
        range(len(eligible)),
        200
    )

    # Separate hidden records from remaining records
    test = eligible.iloc[selected].copy()
    train = eligible.drop(index=selected).copy()

    actual = test["monthly_charges_inr"]

    # Strategy 1: Global mean
    global_mean = train[
        "monthly_charges_inr"
    ].mean()

    mae_mean = (
        actual - global_mean
    ).abs().mean()

    # Strategy 2: Global median
    global_median = train[
        "monthly_charges_inr"
    ].median()

    mae_median = (
        actual - global_median
    ).abs().mean()

    # Strategy 3: Plan-specific median
    plan_medians = train.groupby(
        "plan_id"
    )["monthly_charges_inr"].median()

    predictions = test["plan_id"].map(
        plan_medians
    )

    assert predictions.notna().all()

    mae_plan = (
        actual - predictions
    ).abs().mean()

    # Create experiment results
    results = pd.DataFrame([
        {
            "strategy": "global_mean",
            "mae_inr": round(float(mae_mean), 2)
        },
        {
            "strategy": "global_median",
            "mae_inr": round(float(mae_median), 2)
        },
        {
            "strategy": "plan_median",
            "mae_inr": round(float(mae_plan), 2)
        }
    ])

    # Save measured results
    results.to_csv(
        OUTPUT_DIR / "imputation_experiment.csv",
        index=False
    )

    print("\nIMPUTATION EXPERIMENT")
    print("=" * 55)
    print("Eligible subscribers:", len(eligible))
    print("Hidden charges:", len(test))
    print("Remaining records:", len(train))
    print(results.to_string(index=False))

    best = results.loc[
        results["mae_inr"].idxmin()
    ]

    print("\nBest strategy:", best["strategy"])
    print("Lowest MAE:", best["mae_inr"])

    print(
        "Extra error using global mean:",
        round(mae_mean - mae_plan, 2)
    )

    print(
        "Extra error using global median:",
        round(mae_median - mae_plan, 2)
    )

    print("=" * 55)

    return results


if __name__ == "__main__":
    main()
    imputation_experiment()
