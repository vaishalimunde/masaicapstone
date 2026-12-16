
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats
import json


DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)


def load_closed_tickets():

    tickets = pd.read_csv(
        CLEAN_DIR / "tickets.csv"
    )

    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"],
        errors="coerce"
    )

    closed = tickets.dropna(
        subset=["resolution_hours"]
    ).copy()

    return closed


def descriptive_statistics(closed):

    values = closed["resolution_hours"]

    results = {
        "n": len(values),
        "mean": values.mean(),
        "median": values.median(),
        "std_sample": values.std(ddof=1),
        "std_population": values.std(ddof=0),
        "skew": values.skew(),
        "q1": values.quantile(0.25),
        "q3": values.quantile(0.75)
    }

    report = pd.DataFrame([
        {
            "metric": metric,
            "value": round(float(value), 2)
        }
        for metric, value in results.items()
    ])

    report.to_csv(
        OUTPUT_DIR / "descriptives.csv",
        index=False
    )

    print("\nDESCRIPTIVE STATISTICS")
    print("=" * 50)
    print(report.to_string(index=False))

    return report


def detect_outliers(closed):

    values = closed["resolution_hours"]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    results = []

    # IQR outlier detection
    for k in [1.0, 1.5, 3.0]:

        upper_fence = q3 + k * iqr

        count = int(
            (values > upper_fence).sum()
        )

        results.append({
            "method": "IQR",
            "parameter": k,
            "count": count
        })

    # Z-score outlier detection
    mean = values.mean()
    std_population = values.std(ddof=0)

    z_scores = (
        values - mean
    ) / std_population

    count = int(
        (z_scores.abs() > 3).sum()
    )

    results.append({
        "method": "z-score",
        "parameter": 3,
        "count": count
    })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "outliers.csv",
        index=False
    )

    print("\nOUTLIER DETECTION")
    print("=" * 50)
    print(report.to_string(index=False))

    return report


def main():

    closed = load_closed_tickets()

    print("Closed tickets:", len(closed))

    assert len(closed) == 3492

    descriptive_statistics(closed)
    detect_outliers(closed)

    print("\nPart C Task 1 completed successfully")


if __name__ == "__main__":
    main()
