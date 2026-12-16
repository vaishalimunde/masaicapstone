
# SQLite rounds exact halves away from zero, while
# pandas rounds to the nearest even digit.
# Therefore, results may differ by 0.01.
# An additional 1e-9 allows for floating-point error.

import sqlite3
import re
import time
from pathlib import Path

import pandas as pd
import numpy as np
import duckdb


DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

TOLERANCE = 0.01 + 1e-9

OUTPUT_DIR.mkdir(exist_ok=True)


# Load cleaned datasets

subscribers = pd.read_csv(
    CLEAN_DIR / "subscribers.csv"
)

plans = pd.read_csv(
    DATA_DIR / "plans.csv"
)

tickets = pd.read_csv(
    CLEAN_DIR / "tickets.csv"
)

monthly_usage = pd.read_csv(
    CLEAN_DIR / "monthly_usage.csv"
)


# Read named SQL queries

def load_queries():
    text = Path("queries.sql").read_text(
        encoding="utf-8"
    )

    parts = re.split(
        r"^-- name: (\w+)\s*$",
        text,
        flags=re.M
    )

    return {
        name: sql.strip().rstrip(";")
        for name, sql in zip(
            parts[1::2],
            parts[2::2]
        )
    }


QUERIES = load_queries()


# Q02: Plan summary using pandas

def pandas_q02():
    merged = subscribers.merge(
        plans[["plan_id"]],
        on="plan_id",
        how="inner"
    )

    result = merged.groupby(
        "plan_id",
        as_index=False
    ).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", "mean")
    )

    result["churn_rate_pct"] *= 100

    result["avg_charges_inr"] = (
        result["avg_charges_inr"].round(2)
    )

    result["churn_rate_pct"] = (
        result["churn_rate_pct"].round(2)
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


# Q03: Left join including unused plans

def pandas_q03():
    counts = (
        subscribers.groupby("plan_id")
        ["subscriber_id"]
        .count()
        .reset_index(name="subscribers")
    )

    result = plans[
        ["plan_id", "plan_name"]
    ].merge(
        counts,
        on="plan_id",
        how="left"
    )

    result["subscribers"] = (
        result["subscribers"]
        .fillna(0)
        .astype(int)
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


# Q05: Set operations using Python sets

def pandas_q05():
    billing = set(
        tickets.loc[
            tickets["category"] == "billing",
            "subscriber_id"
        ]
    )

    router = set(
        tickets.loc[
            tickets["category"] == "router",
            "subscriber_id"
        ]
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])


# Q07: Top three subscribers per city

def pandas_q07():
    df = subscribers.copy()

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    df["row_num"] = (
        df.groupby("city").cumcount() + 1
    )

    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    result = df.loc[
        df["row_num"] <= 3,
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr"
        ]
    ]

    return result.sort_values(
        ["city", "row_num"]
    ).reset_index(drop=True)


# Q08: Usage trends using shift and rolling

def pandas_q08():
    df = monthly_usage.copy()

    df = df.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    df["usage_sep_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .shift(1)
    )

    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(
            lambda x: x.rolling(
                window=3,
                min_periods=1
            ).mean()
        )
        .round(2)
    )

    previous = df["usage_sep_gb"].replace(
        0, np.nan
    )

    df["usage_change_pct"] = (
        100.0 * (df["data_gb"] - previous)
        / previous
    ).round(2)

    df["usage_oct_gb"] = df["data_gb"]

    result = df.loc[
        df["month"] == "2026-10",
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    ]

    return result.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)


# DuckDB query execution on DataFrames

def duckdb_query(query_name):
    # DuckDB discovers these pandas DataFrames
    # by their variable names.
    return duckdb.sql(
        QUERIES[query_name]
    ).df()


# Compare SQL and independent engine results

def compare_results(sql_df, other_df):

    if sql_df.shape != other_df.shape:
        return False

    if list(sql_df.columns) != list(other_df.columns):
        return False

    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    for column in sql_df.columns:

        if pd.api.types.is_numeric_dtype(
            sql_df[column]
        ):
            a = sql_df[column].to_numpy(
                dtype=float
            )

            b = other_df[column].to_numpy(
                dtype=float
            )

            if not np.isclose(
                a,
                b,
                atol=TOLERANCE,
                rtol=0,
                equal_nan=True
            ).all():
                print("Mismatch:", column)
                return False

        else:
            a = sql_df[column].astype("string")
            b = other_df[column].astype("string")

            if not a.equals(b):
                print("Mismatch:", column)
                return False

    return True


# Measure execution time

def timed_run(function):
    start = time.perf_counter()

    result = function()

    seconds = time.perf_counter() - start

    return result, seconds


# Main reconciliation workflow

def main():

    con = sqlite3.connect(
        DATA_DIR / "care.db"
    )

    con.execute("PRAGMA foreign_keys = ON")

    reconciliation = []
    timings = []

    pandas_functions = {
        "q02_plan_summary": pandas_q02,
        "q03_plan_leftjoin": pandas_q03,
        "q05_set_operations": pandas_q05,
        "q07_top_per_city": pandas_q07,
        "q08_usage_trend": pandas_q08
    }

    benchmark_queries = [
        "q07_top_per_city",
        "q08_usage_trend"
    ]

    try:
        print("\nENGINE RECONCILIATION")
        print("=" * 60)

        for query_name, function in (
            pandas_functions.items()
        ):

            sql_df, sql_seconds = timed_run(
                lambda: pd.read_sql_query(
                    QUERIES[query_name],
                    con
                )
            )

            pandas_df, pandas_seconds = (
                timed_run(function)
            )

            match = compare_results(
                sql_df,
                pandas_df
            )

            reconciliation.append({
                "query": query_name,
                "engine": "pandas",
                "rows_sql": len(sql_df),
                "rows_other": len(pandas_df),
                "match": match
            })

            print(
                query_name,
                "| pandas |",
                match
            )

            if query_name in benchmark_queries:

                timings.append({
                    "engine": "SQLite",
                    "query": query_name,
                    "seconds": sql_seconds
                })

                timings.append({
                    "engine": "pandas",
                    "query": query_name,
                    "seconds": pandas_seconds
                })

                duck_df, duck_seconds = timed_run(
                    lambda: duckdb_query(query_name)
                )

                timings.append({
                    "engine": "DuckDB",
                    "query": query_name,
                    "seconds": duck_seconds
                })

                # Only Q07 requires a DuckDB
                # reconciliation report row.
                if query_name == "q07_top_per_city":

                    duck_match = compare_results(
                        sql_df,
                        duck_df
                    )

                    reconciliation.append({
                        "query": query_name,
                        "engine": "duckdb",
                        "rows_sql": len(sql_df),
                        "rows_other": len(duck_df),
                        "match": duck_match
                    })

                    print(
                        query_name,
                        "| duckdb |",
                        duck_match
                    )

        # Q01 without LIMIT and OFFSET

        unpaged_sql = re.sub(
            r"\bLIMIT\s+\d+\s+OFFSET\s+\d+\s*$",
            "",
            QUERIES["q01_filter"],
            flags=re.IGNORECASE
        )

        unpaged_df = pd.read_sql_query(
            unpaged_sql,
            con
        )

        unpaged_count = len(unpaged_df)

        (
            OUTPUT_DIR / "q01_unpaged_rows.txt"
        ).write_text(
            f"{unpaged_count}\n",
            encoding="utf-8"
        )

        # Save reconciliation report

        reconciliation_df = pd.DataFrame(
            reconciliation
        )

        reconciliation_df.to_csv(
            OUTPUT_DIR /
            "sql_pandas_reconciliation.csv",
            index=False
        )

        # Save measured execution times

        timings_df = pd.DataFrame(timings)

        timings_df.to_csv(
            OUTPUT_DIR / "engine_comparison.csv",
            index=False,
            float_format="%.9f"
        )

        print("\nRECONCILIATION RESULTS")
        print(
            reconciliation_df.to_string(
                index=False
            )
        )

        print("\nENGINE EXECUTION TIMES")
        print(
            timings_df.to_string(
                index=False
            )
        )

        print(
            "\nQ01 unpaged rows:",
            unpaged_count
        )

        assert len(reconciliation_df) == 6
        assert len(timings_df) == 6
        assert unpaged_count == 31

        assert reconciliation_df["match"].all(), (
            "One or more reconciliation tests failed"
        )

        print("=" * 60)
        print("All 6 reconciliation tests: PASSED")
        print("Part B Task 4 completed successfully")

    finally:
        con.close()


if __name__ == "__main__":
    main()
