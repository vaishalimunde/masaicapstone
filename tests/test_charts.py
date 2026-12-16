
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap
)


def load_tickets():
    return pd.read_csv(
        "data/clean/tickets.csv"
    )


def load_features():
    return pd.read_csv(
        "outputs/subscriber_features.csv"
    )


# Test 1: Bar chart title contains a number
def test_city_bar_title_has_a_digit():

    fig = chart_city_bar(load_tickets())

    try:
        ax = fig.axes[0]

        assert any(
            ch.isdigit()
            for ch in ax.get_title()
        )
    finally:
        plt.close(fig)


# Test 2: Bar chart starts at zero
def test_city_bar_y_axis_starts_at_zero():

    fig = chart_city_bar(load_tickets())

    try:
        ax = fig.axes[0]

        assert ax.get_ylim()[0] == 0
    finally:
        plt.close(fig)


# Test 3: Bar chart has no legend
def test_city_bar_has_no_legend():

    fig = chart_city_bar(load_tickets())

    try:
        ax = fig.axes[0]

        assert ax.get_legend() is None
    finally:
        plt.close(fig)


# Test 4: Histogram title contains a number
def test_histogram_title_has_a_digit():

    fig = chart_resolution_hist(
        load_tickets()
    )

    try:
        ax = fig.axes[0]

        assert any(
            ch.isdigit()
            for ch in ax.get_title()
        )
    finally:
        plt.close(fig)


# Test 5: Histogram has more than five bars
def test_histogram_has_enough_bars():

    fig = chart_resolution_hist(
        load_tickets()
    )

    try:
        ax = fig.axes[0]

        assert len(ax.patches) > 5
    finally:
        plt.close(fig)


# Test 6: Heatmap title contains a number
def test_heatmap_title_has_a_digit():

    fig = chart_corr_heatmap(
        load_features()
    )

    try:
        ax = fig.axes[0]

        assert any(
            ch.isdigit()
            for ch in ax.get_title()
        )
    finally:
        plt.close(fig)
