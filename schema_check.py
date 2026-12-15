
import csv
from collections import Counter
from pathlib import Path


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def is_missing(value):
    return (
        value is None
        or str(value).strip() in ["", "NA", "null", "None"]
    )


def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = record.get(field)

        # Check required fields
        if is_missing(value):
            if rules.get("required", False):
                violations.append((field, "required"))
            continue

        # Check data type
        expected_type = rules.get("type")

        if expected_type == "int":
            converted = safe_int(value)

        elif expected_type == "float":
            converted = safe_float(value)

        elif expected_type == "str":
            converted = value if isinstance(value, str) else None

        else:
            converted = value

        if converted is None:
            violations.append((field, "type"))
            continue

        # Check minimum value
        if "min" in rules:
            if converted < rules["min"]:
                violations.append((field, "min"))

        # Check maximum value
        if "max" in rules:
            if converted > rules["max"]:
                violations.append((field, "max"))

        # Check allowed values
        if "allowed" in rules:
            if converted not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations


def validate_dataset(file_path, stage):
    counts = Counter()
    rows_with_any_violation = 0

    with open(file_path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for record in reader:
            violations = validate_record(record, SCHEMA)

            if violations:
                rows_with_any_violation += 1

            counts.update(violations)

    results = []

    for (field, rule), count in sorted(counts.items()):
        results.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    results.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_any_violation
    })

    return results


def main():
    Path("outputs").mkdir(exist_ok=True)

    results = validate_dataset(
        "data/raw_subscribers.csv",
        "raw"
    )

    clean_path = Path("data/clean/subscribers.csv")

    if clean_path.exists():
        results.extend(
            validate_dataset(clean_path, "clean")
        )
    else:
        print("Clean dataset not created yet.")

    with open(
        "outputs/validation_report.csv",
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "stage",
                "field",
                "rule",
                "violations"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nSCHEMA VALIDATION REPORT")
    print("=" * 65)

    for row in results:
        print(
            row["stage"],
            row["field"],
            row["rule"],
            row["violations"],
            sep=" | "
        )

    print("=" * 65)
    print("Saved: outputs/validation_report.csv")


if __name__ == "__main__":
    main()
