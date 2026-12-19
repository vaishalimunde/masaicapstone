
import json
import math
import re


# Single source of truth for extraction rules
CONTRACT = {

    "reasoning": {
        "type": "string",
        "one_sentence": True
    },

    "customer_name": {
        "type": "string",
        "nullable": True
    },

    "product": {
        "type": "string",
        "nullable": True
    },

    "issue_type": {
        "type": "string",
        "allowed": [
            "billing",
            "technical",
            "cancellation",
            "other"
        ]
    },

    "urgency": {
        "type": "string",
        "allowed": [
            "urgent",
            "normal",
            "low"
        ]
    },

    "refund_requested": {
        "type": "boolean"
    },

    "amount_inr": {
        "type": "number",
        "nullable": True
    }
}
# Clean ticket text before sending it to the model
def clean_for_prompt(text):

    return " ".join(
        text.replace("!", "").split()
    )

# Build the extraction prompt
def build_prompt(text, feedback=""):

    instruction = (
        "Write only valid JSON following this contract"
    )

    contract_text = json.dumps(
        CONTRACT,
        ensure_ascii=False,
        sort_keys=True
    )

    lines = [
        instruction,
        contract_text
    ]

    # Include feedback only when retrying
    if feedback:

        lines.append(feedback)

    # Customer message must always be last
    lines.append(
        f"MESSAGE: {text}"
    )

    return "\n".join(lines)


# Reject non-standard JSON numeric constants
def reject_constant(value):

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


# Parse only a valid JSON object
def parse(raw):

    if not isinstance(raw, str):

        raise ValueError(
            "Response must be JSON text"
        )

    try:

        result = json.loads(
            raw,
            parse_constant=reject_constant
        )

    except ValueError as error:

        raise ValueError(
            "Invalid JSON response"
        ) from error

    if not isinstance(result, dict):

        raise ValueError(
            "Response must be a JSON object"
        )

    return result

# Validate the parsed response using CONTRACT
def check(result):

    problems = []

    if not isinstance(result, dict):

        return ["Response must be an object"]

    for key, rules in CONTRACT.items():

        # Check for missing fields
        if key not in result:

            problems.append(
                f"Missing key: {key}"
            )

            continue

        value = result[key]

        expected_type = rules["type"]

        # Handle nullable fields
        if value is None:

            if not rules.get("nullable", False):

                problems.append(
                    f"{key} cannot be null"
                )

            continue

        # Validate string fields
        if expected_type == "string":

            if not isinstance(value, str):

                problems.append(
                    f"{key} must be a string"
                )

                continue

        # Validate boolean fields
        elif expected_type == "boolean":

            if not isinstance(value, bool):

                problems.append(
                    f"{key} must be a boolean"
                )

                continue

        # Validate numeric fields
        elif expected_type == "number":

            valid_number = (
                type(value) in (int, float)
                and (
                    not isinstance(value, float)
                    or math.isfinite(value)
                )
            )

            if not valid_number:

                problems.append(
                    f"{key} must be a number"
                )

                continue

        # Check allowed categories
        if "allowed" in rules:

            if value not in rules["allowed"]:

                problems.append(
                    f"Invalid {key}: {value}"
                )

        # Basic one-sentence reasoning check
        if rules.get("one_sentence", False):

            sentences = [
                part for part in
                re.split(r"[.!?]+(?:\s+|$)", value.strip())
                if part.strip()
            ]

            if len(sentences) != 1:

                problems.append(
                    f"{key} must be one sentence"
                )

    return problems
