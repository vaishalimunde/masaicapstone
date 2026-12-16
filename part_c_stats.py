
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


# if __name__ == "__main__":
#     main()


def sampling_analysis(closed):

    population_mean = closed["resolution_hours"].mean()

    population_city_shares = (
        closed["city"].value_counts(normalize=True)
    )

    # Method 1: Simple random sampling
    srs = closed.sample(
        n=400,
        random_state=7
    )

    # Method 2: Stratified sampling
    stratified = closed.groupby(
        "city",
        group_keys=False
    ).sample(
        frac=400 / len(closed),
        random_state=7
    )

    # Method 3: Convenience sampling
    convenience = closed.sort_values(
        ["city", "ticket_id"]
    ).head(400)

    samples = {
        "srs": srs,
        "stratified": stratified,
        "convenience": convenience
    }

    results = []

    for method, sample in samples.items():

        sample_mean = (
            sample["resolution_hours"].mean()
        )

        mean_error = abs(
            sample_mean - population_mean
        )

        sample_city_shares = (
            sample["city"]
            .value_counts(normalize=True)
            .reindex(
                population_city_shares.index,
                fill_value=0
            )
        )

        # Total variation distance
        city_tvd = 0.5 * (
            sample_city_shares
            - population_city_shares
        ).abs().sum()

        results.append({
            "method": method,
            "n": len(sample),
            "mean_error": round(
                float(mean_error), 6
            ),
            "city_tvd": round(
                float(city_tvd), 6
            )
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "sampling.csv",
        index=False
    )

    print("\nSAMPLING ANALYSIS")
    print("=" * 50)
    print(report.to_string(index=False))

    return report


def central_limit_theorem(closed):

    # Preserve the original CSV row order
    values = closed["resolution_hours"].to_numpy(
        dtype=float
    )

    rng = np.random.default_rng(42)

    sample_size = 50
    number_of_samples = 500

    sample_means = []

    # Draw 500 samples of 50 tickets
    for _ in range(number_of_samples):

        sample = rng.choice(
            values,
            size=sample_size,
            replace=True
        )

        sample_means.append(
            float(np.mean(sample))
        )

    sample_means = np.array(sample_means)

    # Observed standard deviation of sample means
    empirical_sd = np.std(
        sample_means,
        ddof=1
    )

    # Theoretical standard error
    population_sd = np.std(
        values,
        ddof=0
    )

    theoretical_se = (
        population_sd / np.sqrt(sample_size)
    )

    ratio = empirical_sd / theoretical_se

    results = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(ratio),
        "skew_of_means": float(
            pd.Series(sample_means).skew()
        ),
        "skew_of_population": float(
            pd.Series(values).skew()
        )
    }

    with open(
        OUTPUT_DIR / "clt.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nCENTRAL LIMIT THEOREM")
    print("=" * 50)

    for key, value in results.items():
        print(f"{key}: {value:.6f}")

    return results


def main():

    closed = load_closed_tickets()

    print("Closed tickets:", len(closed))

    assert len(closed) == 3492

    # Task C1
    descriptive_statistics(closed)
    detect_outliers(closed)

    # Task C2
    sampling_analysis(closed)
    central_limit_theorem(closed)

    print("\nPart C Task 1 completed successfully")
    print("Part C Task 2 completed successfully")


if __name__ == "__main__":
    main()

