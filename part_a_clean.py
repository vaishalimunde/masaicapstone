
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


if __name__ == "__main__":
    audit_subscribers()
