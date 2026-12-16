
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


# if __name__ == "__main__":
#     main()


def hypothesis_tests(closed):

    alpha = 0.05
    results = []

    def add_result(test_id, description, statistic, df, p_value):

        decision = (
            "reject_H0"
            if p_value < alpha
            else "fail_to_reject_H0"
        )

        results.append({
            "test_id": test_id,
            "description": description,
            "statistic": round(float(statistic), 2),
            "df": int(df),
            "p_value": float(p_value),
            "decision": decision
        })

    # =====================================
    # T1: One-sample t-test
    # =====================================

    values = closed["resolution_hours"].to_numpy(
        dtype=float
    )

    n = len(values)
    sample_mean = np.mean(values)
    sample_std = np.std(values, ddof=1)

    t1 = (
        (sample_mean - 24)
        / (sample_std / np.sqrt(n))
    )

    df1 = n - 1

    p1 = 2 * stats.t.sf(
        abs(t1),
        df1
    )

    add_result(
        "T1",
        "Mean resolution time versus 24 hours",
        t1,
        df1,
        p1
    )

    # =====================================
    # T2: Independent two-sample t-test
    # =====================================

    dates = pd.to_datetime(
        closed["created_at"],
        format="mixed"
    )

    weekday = closed.loc[
        dates.dt.dayofweek < 5,
        "resolution_hours"
    ].to_numpy(dtype=float)

    weekend = closed.loc[
        dates.dt.dayofweek >= 5,
        "resolution_hours"
    ].to_numpy(dtype=float)

    n1 = len(weekday)
    n2 = len(weekend)

    mean1 = np.mean(weekday)
    mean2 = np.mean(weekend)

    var1 = np.var(weekday, ddof=1)
    var2 = np.var(weekend, ddof=1)

    standard_error = np.sqrt(
        var1 / n1 + var2 / n2
    )

    t2 = (
        (mean1 - mean2)
        / standard_error
    )

    # Simplified df required by assignment
    df2 = n1 + n2 - 2

    p2 = 2 * stats.t.sf(
        abs(t2),
        df2
    )

    add_result(
        "T2",
        "Weekday versus weekend resolution time",
        t2,
        df2,
        p2
    )

    # =====================================
    # T3: Paired t-test
    # =====================================

    agents = pd.read_csv(
        DATA_DIR / "agents.csv"
    )

    differences = (
        agents["hours_before"]
        - agents["hours_after"]
    ).to_numpy(dtype=float)

    n_agents = len(differences)

    mean_difference = np.mean(differences)

    std_difference = np.std(
        differences,
        ddof=1
    )

    t3 = (
        mean_difference
        / (std_difference / np.sqrt(n_agents))
    )

    df3 = n_agents - 1

    p3 = 2 * stats.t.sf(
        abs(t3),
        df3
    )

    add_result(
        "T3",
        "Agent resolution hours before versus after",
        t3,
        df3,
        p3
    )

    # =====================================
    # T4: One-way ANOVA
    # =====================================

    metro_cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    metro = closed.loc[
        closed["city"].isin(metro_cities)
    ].copy()

    groups = [
        metro.loc[
            metro["city"] == city,
            "resolution_hours"
        ].to_numpy(dtype=float)
        for city in metro_cities
    ]

    f_statistic, p4 = stats.f_oneway(
        *groups
    )

    df4 = len(groups) - 1

    add_result(
        "T4",
        "Mean resolution time across four metro cities",
        f_statistic,
        df4,
        p4
    )

    # =====================================
    # T5: Chi-square test of independence
    # =====================================

    contingency_table = pd.crosstab(
        metro["city"],
        metro["channel"]
    )

    chi2, p5, df5, expected = (
        stats.chi2_contingency(
            contingency_table
        )
    )

    add_result(
        "T5",
        "Association between metro city and channel",
        chi2,
        df5,
        p5
    )

    # =====================================
    # Save all hypothesis test results
    # =====================================

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "hypothesis_tests.csv",
        index=False
    )

    print("\nHYPOTHESIS TESTS")
    print("=" * 80)
    print(report.to_string(index=False))

    print("\nCITY AND CHANNEL CONTINGENCY TABLE")
    print(contingency_table)

    print("\nTotal hypothesis tests:", len(report))
    print(
        "Rejected H0:",
        (report["decision"] == "reject_H0").sum()
    )
    print(
        "Failed to reject H0:",
        (report["decision"] == "fail_to_reject_H0").sum()
    )

    return report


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

    # Task C3
    hypothesis_tests(closed)

    print("\nPart C Task 1 completed successfully")
    print("Part C Task 2 completed successfully")
    print("Part C Task 3 completed successfully")


def confidence_intervals(closed):

    cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    results = []

    for city in cities:

        values = closed.loc[
            closed["city"] == city,
            "resolution_hours"
        ].to_numpy(dtype=float)

        n = len(values)
        mean = np.mean(values)
        std = np.std(values, ddof=1)

        standard_error = std / np.sqrt(n)

        t_critical = stats.t.ppf(
            0.975, df=n - 1
        )

        margin = t_critical * standard_error

        results.append({
            "city": city,
            "n": n,
            "mean": round(mean, 2),
            "ci_low": round(mean - margin, 2),
            "ci_high": round(mean + margin, 2)
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    print("\nCONFIDENCE INTERVALS")
    print("=" * 50)
    print(report.to_string(index=False))

    return report


def error_rates(closed):

    values = closed["resolution_hours"].to_numpy(
        dtype=float
    )

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160)
    ]

    results = []

    for true_mean, sample_size in scenarios:

        # Shift population to the required mean
        population = (
            values - values.mean() + true_mean
        )

        # Fresh generator for each scenario
        rng = np.random.default_rng(11)

        rejected = 0
        studies = 2000

        t_critical = stats.t.ppf(
            0.975,
            df=sample_size - 1
        )

        for _ in range(studies):

            sample = rng.choice(
                population,
                size=sample_size,
                replace=True
            )

            sample_mean = np.mean(sample)

            sample_std = np.std(
                sample,
                ddof=1
            )

            standard_error = (
                sample_std / np.sqrt(sample_size)
            )

            t_statistic = (
                (sample_mean - 24)
                / standard_error
            )

            if abs(t_statistic) > t_critical:
                rejected += 1

        rejection_rate = rejected / studies

        results.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejection_rate
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "error_rates.csv",
        index=False
    )

    print("\nERROR RATES AND STATISTICAL POWER")
    print("=" * 50)
    print(report.to_string(index=False))

    return report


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

    # Task C3
    hypothesis_tests(closed)

    # Task C4
    confidence_intervals(closed)
    error_rates(closed)

    print("\nPart C Tasks 1 to 4 completed successfully")


if __name__ == "__main__":
    main()


