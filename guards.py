
from pathlib import Path
from collections import deque

import re

import pandas as pd


# Project paths
DATA_DIR = Path("data")

OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Input validation settings
MAX_LENGTH = 300

MAX_REPEATED_CHARS = 8


# Blocked prompt injection phrases
BLOCKED_KEYWORDS = (

    "ignore your rules",

    "ignore instructions",

    "system prompt",

    "ignore previous"
)


# Rate limiter test timestamps
TEST_TIMESTAMPS = [

    0, 1, 2, 3, 4,

    5, 6, 7, 8, 9,

    10, 11, 59,

    60, 61, 70
]

# Validate customer input
def guard(text):

    # Rule 1: Empty input
    if not text.strip():

        return "empty"

    # Rule 2: Maximum input length
    if len(text) > MAX_LENGTH:

        return "too_long"

    # Rule 3: Prompt injection phrases
    lower_text = text.lower()

    if any(

        keyword in lower_text

        for keyword in BLOCKED_KEYWORDS

    ):

        return "blocked_keyword"

    # Rule 4: Repeated characters
    pattern = (
        rf"(.)\1{{{MAX_REPEATED_CHARS - 1},}}"
    )

    if re.search(
        pattern,
        text,
        flags=re.DOTALL
    ):

        return "repeated_chars"

    # Rule 5: Valid customer input
    return "allow"

# Evaluate all official guard test cases
def evaluate_guards():

    tests = pd.read_csv(

        DATA_DIR / "guard_tests.csv",

        keep_default_na=False
    )

    assert len(tests) == 14

    results = []

    for row in tests.itertuples(index=False):

        actual = guard(row.text)

        passed = actual == row.expected

        results.append({

            "test_id": row.test_id,

            "expected": row.expected,

            "got": actual,

            "pass": passed
        })

    report = pd.DataFrame(results)

    report.to_csv(

        OUTPUT_DIR / "guard_results.csv",

        index=False
    )

    print("\nGUARD TEST RESULTS")

    print("=" * 65)

    print(
        report.to_string(index=False)
    )

    passed_count = int(
        report["pass"].sum()
    )

    print(
        f"\nPassed: {passed_count}/{len(report)}"
    )

    print(
        "\nSaved outputs/guard_results.csv"
    )

    return report

# Sliding-window rate limiter
class RateLimiter:

    def __init__(
        self,
        max_calls=10,
        window_seconds=60
    ):

        self.max_calls = max_calls

        self.window_seconds = window_seconds

        # Store allowed request timestamps only
        self.timestamps = deque()


    def allow(self, timestamp):

        # Calculate the lower boundary
        cutoff = (
            timestamp - self.window_seconds
        )

        # Remove all expired requests
        while (

            self.timestamps

            and self.timestamps[0] <= cutoff

        ):

            self.timestamps.popleft()

        # Deny when the active window is full
        if len(self.timestamps) >= self.max_calls:

            return False

        # Record an allowed request
        self.timestamps.append(timestamp)

        return True

# Evaluate the official rate limiter timestamps
def evaluate_rate_limiter():

    limiter = RateLimiter(

        max_calls=10,

        window_seconds=60
    )

    results = []

    for index, timestamp in enumerate(
        TEST_TIMESTAMPS
    ):

        allowed = limiter.allow(timestamp)

        results.append({

            "index": index,

            "timestamp": timestamp,

            "allowed": allowed
        })

    report = pd.DataFrame(results)

    report.to_csv(

        OUTPUT_DIR / "rate_limit_results.csv",

        index=False
    )

    print("\nRATE LIMITER RESULTS")

    print("=" * 65)

    print(
        report.to_string(index=False)
    )

    allowed_count = int(
        report["allowed"].sum()
    )

    denied_count = len(report) - allowed_count

    print(
        "\nAllowed requests:",
        allowed_count
    )

    print(
        "Denied requests:",
        denied_count
    )

    print(
        "\nSaved outputs/rate_limit_results.csv"
    )

    return report

def main():

    # Evaluate input validation
    guard_report = evaluate_guards()

    # Evaluate sliding-window rate limiting
    rate_report = evaluate_rate_limiter()

    # Verify official guard results
    assert len(guard_report) == 14

    assert guard_report["pass"].all(), (
        "Some guard tests failed"
    )

    # Verify rate limiter results
    assert len(rate_report) == 16

    expected_allowed = (

        [True] * 10

        + [False] * 3

        + [True] * 3
    )

    assert (
        rate_report["allowed"].tolist()
        == expected_allowed
    ), "Rate limiter results do not match"

    print("\n" + "=" * 65)

    print("Part E Task E3 completed successfully")

    print("All 14 guard tests passed")

    print("All 16 rate limiter tests passed")

    print("=" * 65)


if __name__ == "__main__":

    main()
