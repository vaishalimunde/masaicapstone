
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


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


def main():

    df = load_features()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = (
        split_data(X, y)
    )

    # Task 1
    split_and_baseline(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nPart D Task 1 completed successfully")


if __name__ == "__main__":
    main()
