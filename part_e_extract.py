
from pathlib import Path
import json

import pandas as pd

from mock_llm import mock_extract

from contract import (
    clean_for_prompt,
    build_prompt,
    parse,
    check
)


# Project paths
DATA_DIR = Path("data")

CLEAN_DIR = DATA_DIR / "clean"

OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SAMPLE_SIZE = 300

# Extract structured information from one ticket
def extract(ticket_id, text, max_attempts):

    if max_attempts < 1:

        raise ValueError(
            "max_attempts must be at least 1"
        )

    feedback = ""

    total_prompt_chars = 0

    failure_reason = ""

    for attempt in range(1, max_attempts + 1):

        # Build prompt with previous feedback
        prompt = build_prompt(
            text,
            feedback
        )

        # Count every prompt, including retries
        total_prompt_chars += len(prompt)

        # Call the provided offline model
        raw = mock_extract(
            prompt,
            ticket_id,
            attempt
        )

        # Step 1: Strict JSON parsing
        try:

            result = parse(raw)

        except ValueError as error:

            failure_reason = "parse"

            feedback = (
                "Your previous response was invalid: "
                + str(error)
            )

            continue

        # Step 2: Contract validation
        problems = check(result)

        if problems:

            failure_reason = "validation"

            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )

            continue

        # Step 3: Accept valid response
        return {

            "ticket_id": ticket_id,

            "status": "accepted",

            "attempts": attempt,

            "failure_reason": "",

            "issue_type": result["issue_type"],

            "urgency": result["urgency"],

            "prompt_chars": total_prompt_chars
        }

    # Step 4: Reject after all attempts fail
    return {

        "ticket_id": ticket_id,

        "status": "rejected",

        "attempts": max_attempts,

        "failure_reason": failure_reason,

        "issue_type": "",

        "urgency": "",

        "prompt_chars": total_prompt_chars
    }

# Extract structured information from one ticket
def extract(ticket_id, text, max_attempts):

    if max_attempts < 1:

        raise ValueError(
            "max_attempts must be at least 1"
        )

    feedback = ""

    total_prompt_chars = 0

    failure_reason = ""

    for attempt in range(1, max_attempts + 1):

        # Build prompt with previous feedback
        prompt = build_prompt(
            text,
            feedback
        )

        # Count every prompt, including retries
        total_prompt_chars += len(prompt)

        # Call the provided offline model
        raw = mock_extract(
            prompt,
            ticket_id,
            attempt
        )

        # Step 1: Strict JSON parsing
        try:

            result = parse(raw)

        except ValueError as error:

            failure_reason = "parse"

            feedback = (
                "Your previous response was invalid: "
                + str(error)
            )

            continue

        # Step 2: Contract validation
        problems = check(result)

        if problems:

            failure_reason = "validation"

            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )

            continue

        # Step 3: Accept valid response
        return {

            "ticket_id": ticket_id,

            "status": "accepted",

            "attempts": attempt,

            "failure_reason": "",

            "issue_type": result["issue_type"],

            "urgency": result["urgency"],

            "prompt_chars": total_prompt_chars
        }

    # Step 4: Reject after all attempts fail
    return {

        "ticket_id": ticket_id,

        "status": "rejected",

        "attempts": max_attempts,

        "failure_reason": failure_reason,

        "issue_type": "",

        "urgency": "",

        "prompt_chars": total_prompt_chars
    }
 
# Extract structured information from one ticket
def extract(ticket_id, text, max_attempts):

    if max_attempts < 1:

        raise ValueError(
            "max_attempts must be at least 1"
        )

    feedback = ""

    total_prompt_chars = 0

    failure_reason = ""

    for attempt in range(1, max_attempts + 1):

        # Build prompt with previous feedback
        prompt = build_prompt(
            text,
            feedback
        )

        # Count every prompt, including retries
        total_prompt_chars += len(prompt)

        # Call the provided offline model
        raw = mock_extract(
            prompt,
            ticket_id,
            attempt
        )

        # Step 1: Strict JSON parsing
        try:

            result = parse(raw)

        except ValueError as error:

            failure_reason = "parse"

            feedback = (
                "Your previous response was invalid: "
                + str(error)
            )

            continue

        # Step 2: Contract validation
        problems = check(result)

        if problems:

            failure_reason = "validation"

            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )

            continue

        # Step 3: Accept valid response
        return {

            "ticket_id": ticket_id,

            "status": "accepted",

            "attempts": attempt,

            "failure_reason": "",

            "issue_type": result["issue_type"],

            "urgency": result["urgency"],

            "prompt_chars": total_prompt_chars
        }

    # Step 4: Reject after all attempts fail
    return {

        "ticket_id": ticket_id,

        "status": "rejected",

        "attempts": max_attempts,

        "failure_reason": failure_reason,

        "issue_type": "",

        "urgency": "",

        "prompt_chars": total_prompt_chars
    }

# Load the first 300 tickets in ticket ID order
def load_ticket_sample():

    tickets = pd.read_csv(
        CLEAN_DIR / "tickets.csv",
        keep_default_na=False
    )

    sample = (
        tickets
        .sort_values("ticket_id")
        .head(SAMPLE_SIZE)
        .copy()
        .reset_index(drop=True)
    )

    assert len(sample) == SAMPLE_SIZE

    assert sample["ticket_id"].is_unique

    print("\nTICKET SAMPLE")
    print("=" * 60)

    print("Total tickets:", len(sample))

    print(
        "First ticket:",
        sample.iloc[0]["ticket_id"]
    )

    print(
        "Last ticket:",
        sample.iloc[-1]["ticket_id"]
    )

    return sample

# Measure prompt cleaning savings
def analyze_prompt_cleaning(sample):

    sample = sample.copy()

    chars_before = int(
        sample["text"].str.len().sum()
    )

    sample["clean_text"] = (
        sample["text"].apply(clean_for_prompt)
    )

    chars_after = int(
        sample["clean_text"].str.len().sum()
    )

    reduction_pct = (
        (chars_before - chars_after)
        / chars_before
        * 100
    )

    report = {

        "chars_before": chars_before,

        "chars_after": chars_after,

        "reduction_pct": round(
            reduction_pct, 2
        )
    }

    with open(
        OUTPUT_DIR / "prompt_cleaning.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nPROMPT CLEANING RESULTS")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    return sample

# Compare one, two and three maximum attempts
def compare_attempts(sample):

    tradeoff_rows = []

    results_two_attempts = None

    for max_attempts in [1, 2, 3]:

        print(
            f"\nRunning max_attempts = {max_attempts}"
        )

        records = []

        for row in sample.itertuples(index=False):

            result = extract(
                row.ticket_id,
                row.clean_text,
                max_attempts
            )

            records.append(result)

        results = pd.DataFrame(records)

        accepted = int(
            (results["status"] == "accepted").sum()
        )

        rejected = int(
            (results["status"] == "rejected").sum()
        )

        total_calls = int(
            results["attempts"].sum()
        )

        mean_attempts = (
            total_calls / len(sample)
        )

        total_prompt_chars = int(
            results["prompt_chars"].sum()
        )

        assert accepted + rejected == len(sample)

        tradeoff_rows.append({

            "max_attempts": max_attempts,

            "accepted": accepted,

            "rejected": rejected,

            "mean_attempts": round(
                mean_attempts, 4
            ),

            "prompt_chars": total_prompt_chars
        })

        print("Accepted:", accepted)

        print("Rejected:", rejected)

        print("Total model calls:", total_calls)

        print(
            "Mean attempts:",
            round(mean_attempts, 4)
        )

        print(
            "Prompt characters:",
            total_prompt_chars
        )

        # Save detailed results only for two attempts
        if max_attempts == 2:

            results_two_attempts = results[
                [
                    "ticket_id",
                    "status",
                    "attempts",
                    "failure_reason",
                    "issue_type",
                    "urgency"
                ]
            ].copy()

            results_two_attempts.to_csv(
                OUTPUT_DIR / "extraction_results.csv",
                index=False
            )

    # Save the three-strategy comparison
    tradeoff = pd.DataFrame(
        tradeoff_rows
    )

    tradeoff.to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        index=False,
        float_format="%.4f"
    )

    print("\nEXTRACTION TRADE-OFF")
    print("=" * 60)

    print(
        tradeoff.to_string(index=False)
    )

    return results_two_attempts, tradeoff

# Compare extracted issue types against ticket categories
def evaluate_extraction_quality(sample, results):

    category_mapping = {

        "billing": "billing",

        "router": "technical",

        "roaming": "technical",

        "sim": "technical",

        "cancellation": "cancellation",

        "other": "other"
    }

    accepted = results[
        results["status"] == "accepted"
    ].copy()

    evaluation = accepted.merge(

        sample[
            [
                "ticket_id",
                "category"
            ]
        ],

        on="ticket_id",

        how="left",

        validate="one_to_one"
    )

    evaluation["expected_issue_type"] = (
        evaluation["category"]
        .map(category_mapping)
    )

    assert evaluation[
        "expected_issue_type"
    ].notna().all()

    matches = (
        evaluation["issue_type"]
        == evaluation["expected_issue_type"]
    )

    agreement = float(
        matches.mean()
    )

    report = {

        "accepted": int(len(evaluation)),

        "issue_type_agreement": round(
            agreement, 6
        )
    }

    with open(
        OUTPUT_DIR / "extraction_quality.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nEXTRACTION QUALITY")
    print("=" * 60)

    print(
        "Accepted tickets:",
        len(evaluation)
    )

    print(
        "Matching issue types:",
        int(matches.sum())
    )

    print(
        "Mismatched issue types:",
        int((~matches).sum())
    )

    print(
        "Agreement:",
        round(agreement, 6)
    )

    return report

def main():

    # Load the first 300 tickets
    sample = load_ticket_sample()

    # Clean text and calculate character savings
    sample = analyze_prompt_cleaning(
        sample
    )

    # Compare retry strategies
    results, tradeoff = compare_attempts(
        sample
    )

    # Measure extraction quality
    quality = evaluate_extraction_quality(
        sample,
        results
    )

    # Basic output checks
    assert len(results) == 300

    assert len(tradeoff) == 3

    assert (
        tradeoff["prompt_chars"]
        .diff()
        .dropna()
        .gt(0)
        .all()
    )

    print("\n" + "=" * 60)

    print("Part E Task E1 execution completed")

    print("=" * 60)


if __name__ == "__main__":

    main()
