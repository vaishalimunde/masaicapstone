from pathlib import Path
import json

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

CLEAN_DIR = DATA_DIR / "clean"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


QUEUE_SIZE = 25


URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}


RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}
def load_data():

    extractions = pd.read_csv(
        OUTPUT_DIR / "extraction_results.csv"
    )

    tickets = pd.read_csv(
        CLEAN_DIR / "tickets.csv"
    )

    scores = pd.read_csv(
        OUTPUT_DIR / "churn_scores.csv"
    )

    features = pd.read_csv(
        OUTPUT_DIR / "subscriber_features.csv"
    )

    # Validate input sizes
    assert len(extractions) == 300
    assert len(tickets) == 3568
    assert len(scores) == 2388
    assert len(features) == 2388

    # Validate unique identifiers
    assert extractions["ticket_id"].is_unique
    assert tickets["ticket_id"].is_unique

    assert scores["subscriber_id"].is_unique
    assert features["subscriber_id"].is_unique

    # Validate churn labels
    assert features["churned"].isin([0, 1]).all()

    assert features["churned"].sum() == 331

    print("\nINPUT DATA VALIDATION")

    print("Extractions:", len(extractions))
    print("Clean tickets:", len(tickets))
    print("Churn scores:", len(scores))
    print("Subscriber features:", len(features))

    return extractions, tickets, scores, features
def filter_accepted(extractions):

    accepted = extractions.loc[
        extractions["status"] == "accepted",
        [
            "ticket_id",
            "urgency",
            "issue_type"
        ]
    ].copy()

    assert len(accepted) == 293

    assert accepted[
        ["ticket_id", "urgency", "issue_type"]
    ].notna().all().all()

    assert accepted["urgency"].isin(
        URGENCY_ORDER.keys()
    ).all()

    print("\nEXTRACTION SUMMARY")

    print("Accepted tickets:", len(accepted))

    print(
        "Rejected tickets:",
        len(extractions) - len(accepted)
    )

    print("\nUrgency distribution:")

    print(
        accepted["urgency"].value_counts()
    )

    return accepted
def prepare_queue_data(
    accepted,
    tickets,
    scores
):

    # Attach subscriber ID and creation time
    merged = accepted.merge(

        tickets[
            [
                "ticket_id",
                "subscriber_id",
                "created_at"
            ]
        ],

        on="ticket_id",

        how="left",

        validate="one_to_one"
    )

    assert len(merged) == 293

    assert merged["subscriber_id"].notna().all()

    assert merged["created_at"].notna().all()

    # Attach churn scores and risk bands
    merged = merged.merge(

        scores[
            [
                "subscriber_id",
                "risk_band",
                "churn_probability"
            ]
        ],

        on="subscriber_id",

        how="left",

        validate="many_to_one"
    )

    assert len(merged) == 293

    assert merged["risk_band"].notna().all()

    assert merged[
        "churn_probability"
    ].notna().all()

    assert merged["risk_band"].isin(
        RISK_ORDER.keys()
    ).all()

    assert merged["churn_probability"].between(
        0, 1
    ).all()

    # Convert creation time to datetime
    merged["created_at"] = pd.to_datetime(
        merged["created_at"],
        errors="raise"
    )

    assert merged["created_at"].notna().all()

    # Create sorting columns
    merged["urgency_rank"] = (
        merged["urgency"].map(URGENCY_ORDER)
    )

    merged["risk_rank"] = (
        merged["risk_band"].map(RISK_ORDER)
    )

    print("\nMERGED DATA SUMMARY")

    print("Total rows:", len(merged))

    print(
        "Distinct subscribers:",
        merged["subscriber_id"].nunique()
    )

    print("\nRisk-band distribution:")

    print(
        merged["risk_band"].value_counts()
    )

    return merged
def build_urgency_only_queue(df):

    queue = (
        df.sort_values(

            by=[
                "urgency_rank",
                "created_at",
                "ticket_id"
            ],

            ascending=[
                True,
                True,
                True
            ]
        )

        .head(QUEUE_SIZE)

        .copy()

        .reset_index(drop=True)
    )

    assert len(queue) == QUEUE_SIZE

    assert queue["ticket_id"].is_unique

    print("\nURGENCY-ONLY QUEUE")

    print(
        queue[
            [
                "ticket_id",
                "subscriber_id",
                "urgency",
                "risk_band",
                "created_at"
            ]
        ].head(10).to_string(index=False)
    )

    return queue
def build_risk_aware_queue(df):

    queue = (
        df.sort_values(

            by=[
                "urgency_rank",
                "risk_rank",
                "created_at",
                "ticket_id"
            ],

            ascending=[
                True,
                True,
                True,
                True
            ]
        )

        .head(QUEUE_SIZE)

        .copy()

        .reset_index(drop=True)
    )

    assert len(queue) == QUEUE_SIZE

    assert queue["ticket_id"].is_unique

    assert queue["urgency"].eq(
        "urgent"
    ).all()

    print("\nRISK-AWARE QUEUE")

    print(
        queue[
            [
                "ticket_id",
                "subscriber_id",
                "urgency",
                "issue_type",
                "risk_band",
                "churn_probability"
            ]
        ].head(10).to_string(index=False)
    )

    return queue
def calculate_queue_metrics(queue, features):

    # Count each subscriber only once
    subscribers = queue[
        ["subscriber_id"]
    ].drop_duplicates()

    evaluation = subscribers.merge(

        features[
            [
                "subscriber_id",
                "churned"
            ]
        ],

        on="subscriber_id",

        how="left",

        validate="one_to_one"
    )

    assert evaluation["churned"].notna().all()

    distinct_subscribers = len(evaluation)

    churners = int(
        evaluation["churned"].sum()
    )

    churn_rate = float(
        evaluation["churned"].mean()
    )

    return {
        "distinct_subscribers": distinct_subscribers,
        "churners": churners,
        "churn_rate": churn_rate
    }
def evaluate_queues(
    urgency_queue,
    risk_queue,
    features
):

    # Population churn rate
    base_rate = float(
        features["churned"].mean()
    )

    assert base_rate > 0

    # Evaluate both queues
    urgency_metrics = calculate_queue_metrics(
        urgency_queue,
        features
    )

    risk_metrics = calculate_queue_metrics(
        risk_queue,
        features
    )

    # Calculate lift using unrounded rates
    risk_lift = (
        risk_metrics["churn_rate"]
        / base_rate
    )

    # Count Low-band tickets, not subscribers
    low_band_tickets = int(

        urgency_queue["risk_band"]
        .eq("Low")
        .sum()
    )

    results = {

        "base_churn_rate":
            round(base_rate, 4),

        "urgency_only_distinct_subscribers":
            urgency_metrics["distinct_subscribers"],

        "urgency_only_churn_rate":
            round(
                urgency_metrics["churn_rate"],
                4
            ),

        "risk_aware_distinct_subscribers":
            risk_metrics["distinct_subscribers"],

        "risk_aware_churn_rate":
            round(
                risk_metrics["churn_rate"],
                4
            ),

        "risk_aware_lift":
            round(risk_lift, 2),

        "urgency_only_low_band_tickets":
            low_band_tickets
    }

    print("\nQUEUE EVALUATION")

    print(
        json.dumps(
            results,
            indent=4
        )
    )

    print("\nADDITIONAL BUSINESS METRICS")

    print(
        "Urgency-only actual churners:",
        urgency_metrics["churners"]
    )

    print(
        "Risk-aware actual churners:",
        risk_metrics["churners"]
    )

    improvement = (

        risk_metrics["churn_rate"]

        - urgency_metrics["churn_rate"]

    ) * 100

    print(
        "Churn concentration difference:",
        round(improvement, 2),
        "percentage points"
    )

    return results
def save_outputs(risk_queue, results):

    required_columns = [

        "ticket_id",

        "subscriber_id",

        "urgency",

        "issue_type",

        "risk_band",

        "churn_probability"
    ]

    priority_queue = risk_queue[
        required_columns
    ].copy()

    assert priority_queue.shape == (25, 6)

    assert priority_queue.notna().all().all()

    priority_queue.to_csv(

        OUTPUT_DIR / "priority_queue.csv",

        index=False
    )

    with open(

        OUTPUT_DIR / "queue_evaluation.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

        file.write("\n")

    print("\nOUTPUT FILES CREATED")

    print("outputs/priority_queue.csv")

    print("outputs/queue_evaluation.json")
    
def main():

    print("=" * 60)

    print("PART E5 - PRIORITY QUEUE")

    print("=" * 60)

    # Load datasets
    extractions, tickets, scores, features = (
        load_data()
    )

    # Filter accepted extractions
    accepted = filter_accepted(
        extractions
    )

    # Attach customer and risk information
    queue_data = prepare_queue_data(
        accepted,
        tickets,
        scores
    )

    # Generate both queues
    urgency_queue = build_urgency_only_queue(
        queue_data
    )

    risk_queue = build_risk_aware_queue(
        queue_data
    )

    # Evaluate queue performance
    results = evaluate_queues(
        urgency_queue,
        risk_queue,
        features
    )

    # Check assignment acceptance criteria
    assert results[
        "risk_aware_churn_rate"
    ] >= 0.45

    assert results[
        "risk_aware_churn_rate"
    ] >= 3 * results[
        "base_churn_rate"
    ]

    assert results[
        "urgency_only_churn_rate"
    ] <= 0.25

    # Save required outputs
    save_outputs(
        risk_queue,
        results
    )

    print("\n" + "=" * 60)

    print("PART E5 COMPLETED SUCCESSFULLY")

    print("=" * 60)


if __name__ == "__main__":

    main()
