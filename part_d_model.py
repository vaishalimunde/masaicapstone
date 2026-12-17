
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

CATEGORICAL_FEATURES = [
    "line",
    "contract"
]

CANDIDATE_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

TARGET = "churned"


# Load the dataset generated in Part B
def load_features():

    df = pd.read_csv(
        OUTPUT_DIR / "subscriber_features.csv"
    )

    # Preserve the original file order.
    # Do not sort or shuffle the dataset.

    count_columns = [
        "tickets_90d",
        "high_priority_tickets"
    ]

    df[count_columns] = (
        df[count_columns].fillna(0)
    )

    print("\nDATASET INFORMATION")
    print("=" * 50)

    print("Total subscribers:", len(df))
    print("Total churners:", df[TARGET].sum())
    print(
        "Churn rate:",
        round(df[TARGET].mean(), 4)
    )

    assert len(df) == 2388
    assert df[TARGET].sum() == 331

    return df


# Prepare clean machine learning features
def prepare_features(df):

    X = pd.get_dummies(
        df[CANDIDATE_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True
    ).astype(float)

    y = df[TARGET].astype(int)

    print("\nFEATURE INFORMATION")
    print("=" * 50)

    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nEncoded feature columns:")

    for column in X.columns:
        print(column)

    print("\nMissing values:")
    print(X.isna().sum())

    assert X.shape == (2388, 12)

    return X, y


# Create the fixed train-test split
def split_data(X, y):

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    return X_train, X_test, y_train, y_test


# Reusable pipeline for later tasks
def build_pipeline(model):

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )


# Task 1: Lazy baseline
def split_and_baseline(
    X_train,
    X_test,
    y_train,
    y_test
):

    # Predict that every customer will stay
    lazy_predictions = np.zeros(
        len(y_test),
        dtype=int
    )

    lazy_accuracy = accuracy_score(
        y_test,
        lazy_predictions
    )

    lazy_recall = recall_score(
        y_test,
        lazy_predictions,
        zero_division=0
    )

    results = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(lazy_accuracy),
        "lazy_recall": float(lazy_recall)
    }

    with open(
        OUTPUT_DIR / "split_and_baseline.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nTRAIN-TEST SPLIT AND BASELINE")
    print("=" * 50)

    for key, value in results.items():
        print(f"{key}: {value}")

    return results


# Task 2: Prepare potential leakage features
def prepare_leakage_features(df):

    leaks = pd.DataFrame(index=df.index)

    leaks["retention_offer_declined"] = (
        df["retention_offer_declined"].astype(float)
    )

    # Convert cancellation reason into a binary indicator.
    # 1 = cancellation reason exists
    # 0 = cancellation reason is empty

    leaks["cancellation_reason"] = (
        df["cancellation_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )

    return leaks

# Task 2A: Single-feature leakage scan
def leakage_scan(df, y):

    scan_features = df[NUMERIC_FEATURES].copy()

    # Median imputation for the diagnostic scan only
    scan_features["avg_resolution_hours"] = (
        scan_features["avg_resolution_hours"]
        .fillna(
            scan_features["avg_resolution_hours"].median()
        )
    )

    leaks = prepare_leakage_features(df)

    scan_features = pd.concat(
        [scan_features, leaks],
        axis=1
    )

    results = []

    for feature in scan_features.columns:

        raw_auc = roc_auc_score(
            y,
            scan_features[feature]
        )

        # Direction-free ROC-AUC
        adjusted_auc = max(
            raw_auc,
            1 - raw_auc
        )

        results.append({
            "feature": feature,
            "single_feature_auc": adjusted_auc,
            "flagged": adjusted_auc >= 0.90
        })

    report = pd.DataFrame(results)

    report = report.sort_values(
        "single_feature_auc",
        ascending=False
    ).reset_index(drop=True)

    assert len(report) == 11

    report.to_csv(
        OUTPUT_DIR / "leakage_scan.csv",
        index=False,
        float_format="%.6f"
    )

    print("\nSINGLE-FEATURE LEAKAGE SCAN")
    print("=" * 65)
    print(report.to_string(index=False))

    return report

# Task 2B: Compare clean and leaked models
def leakage_model_comparison(
    df,
    X_train,
    X_test,
    y_train,
    y_test
):

    leaks = prepare_leakage_features(df)

    # Use exactly the same training and testing subscribers
    X_train_leaks = pd.concat(
        [
            X_train,
            leaks.loc[X_train.index]
        ],
        axis=1
    )

    X_test_leaks = pd.concat(
        [
            X_test,
            leaks.loc[X_test.index]
        ],
        axis=1
    )

    variants = {
        "clean": (
            X_train,
            X_test
        ),
        "with_leaks": (
            X_train_leaks,
            X_test_leaks
        )
    }

    results = []

    for variant, datasets in variants.items():

        train_data, test_data = datasets

        pipeline = build_pipeline(
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        )

        # Fit only on training rows
        pipeline.fit(
            train_data,
            y_train
        )

        probabilities = pipeline.predict_proba(
            test_data
        )[:, 1]

        test_auc = roc_auc_score(
            y_test,
            probabilities
        )

        # Extract standardised logistic regression coefficients
        coefficients = (
            pipeline.named_steps["logisticregression"]
            .coef_[0]
        )

        abs_coefficients = np.abs(
            coefficients
        )

        largest_index = np.argmax(
            abs_coefficients
        )

        largest_coefficient = (
            abs_coefficients[largest_index]
        )

        other_coefficients = np.delete(
            abs_coefficients,
            largest_index
        )

        median_other_coefficients = np.median(
            other_coefficients
        )

        results.append({
            "variant": variant,
            "test_auc": test_auc,
            "largest_abs_coefficient":
                largest_coefficient,
            "median_abs_other_coefficients":
                median_other_coefficients
        })

        print(f"\nModel: {variant}")
        print("Number of features:", train_data.shape[1])
        print("Test ROC-AUC:", round(test_auc, 4))

        print(
            "Strongest feature:",
            train_data.columns[largest_index]
        )

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv",
        index=False,
        float_format="%.6f"
    )

    print("\nLEAKAGE MODEL COMPARISON")
    print("=" * 65)
    print(report.to_string(index=False))

    return report


def main():

    df = load_features()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = (
        split_data(X, y)
    )

    # Task 1: Split and baseline
    split_and_baseline(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Task 2A: Leakage scan
    leakage_scan(df, y)

    # Task 2B: Logistic regression comparison
    leakage_model_comparison(
        df,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nPart D Task 1 completed successfully")
    print("Part D Task 2 completed successfully")


if __name__ == "__main__":
    main()
