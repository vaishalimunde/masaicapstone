
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns


METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


# Chart 1: City-wise mean resolution hours
def chart_city_bar(tickets):

    df = tickets.copy()

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"],
        errors="coerce"
    )

    closed = df.dropna(
        subset=["resolution_hours"]
    )

    metro = closed[
        closed["city"].isin(METRO_CITIES)
    ]

    city_means = (
        metro.groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        city_means.index,
        city_means.values,
        color="steelblue"
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    highest_city = city_means.idxmax()
    highest_mean = city_means.max()

    ax.set_title(
        f"{highest_city} has the highest mean "
        f"resolution time: {highest_mean:.2f} hours"
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")

    ax.set_ylim(0, highest_mean * 1.2)

    fig.tight_layout()

    return fig


# Chart 2: Resolution hours distribution
def chart_resolution_hist(tickets):

    values = pd.to_numeric(
        tickets["resolution_hours"],
        errors="coerce"
    ).dropna()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=30,
        color="teal",
        edgecolor="white"
    )

    mean = values.mean()
    median = values.median()
    skew = values.skew()

    ax.axvline(
        mean,
        color="red",
        linestyle="--",
        label=f"Mean: {mean:.2f}"
    )

    ax.axvline(
        median,
        color="orange",
        linestyle="--",
        label=f"Median: {median:.2f}"
    )

    ax.set_title(
        f"Resolution times are right-skewed "
        f"(skewness = {skew:.2f})"
    )

    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")

    ax.legend()

    fig.tight_layout()

    return fig


# Chart 3: Subscriber correlation heatmap
def chart_corr_heatmap(features):

    numeric = features.select_dtypes(
        include="number"
    )

    correlation = numeric.corr()

    # Find strongest off-diagonal correlation
    mask = np.triu(
        np.ones(correlation.shape, dtype=bool),
        k=1
    )

    pairs = correlation.where(mask).stack()

    strongest_pair = pairs.abs().idxmax()
    strongest_value = pairs.loc[strongest_pair]

    feature1, feature2 = strongest_pair

    fig, ax = plt.subplots(figsize=(13, 10))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=ax
    )

    ax.set_title(
        f"Strongest correlation: {feature1} vs "
        f"{feature2} ({strongest_value:.2f})",
        wrap=True
    )

    fig.tight_layout()

    return fig
