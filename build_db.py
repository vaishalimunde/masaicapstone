
import sqlite3
import csv
from pathlib import Path


DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")
DB_PATH = DATA_DIR / "care.db"


def connect_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def read_csv(path):
    with open(
        path,
        encoding="utf-8",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def insert_rows(con, table, rows, columns):
    placeholders = ", ".join(
        ["?"] * len(columns)
    )

    column_names = ", ".join(columns)

    sql = (
        f"INSERT INTO {table} "
        f"({column_names}) "
        f"VALUES ({placeholders})"
    )

    values = [
        tuple(row[column] for column in columns)
        for row in rows
    ]

    con.executemany(sql, values)


def build_database():
    OUTPUT_DIR.mkdir(exist_ok=True)

    con = connect_db()

    try:
        # Create database tables
        schema = Path("schema.sql").read_text(
            encoding="utf-8"
        )

        con.executescript(schema)

        with con:
            # 1. Load plans
            plans = read_csv(
                DATA_DIR / "plans.csv"
            )

            insert_rows(
                con,
                "plans",
                plans,
                [
                    "plan_id",
                    "plan_name",
                    "line",
                    "monthly_price_inr",
                    "data_cap_gb"
                ]
            )

            # 2. Load agents
            agents = read_csv(
                DATA_DIR / "agents.csv"
            )

            insert_rows(
                con,
                "agents",
                agents,
                [
                    "agent_id",
                    "agent_name",
                    "city",
                    "hours_before",
                    "hours_after"
                ]
            )

            # 3. Load subscribers
            subscribers = read_csv(
                CLEAN_DIR / "subscribers.csv"
            )

            for row in subscribers:
                # Convert Yes/No to 1/0
                row["autopay"] = {
                    "Yes": 1,
                    "No": 0
                }[row["autopay"]]

                # Empty optional values become SQL NULL
                for column in [
                    "signup_date",
                    "cancellation_reason"
                ]:
                    if row[column] == "":
                        row[column] = None

            insert_rows(
                con,
                "subscribers",
                subscribers,
                [
                    "subscriber_id",
                    "name",
                    "phone",
                    "city",
                    "plan_id",
                    "contract",
                    "tenure_months",
                    "monthly_charges_inr",
                    "support_calls_30d",
                    "autopay",
                    "signup_date",
                    "cancellation_reason",
                    "retention_offer_declined",
                    "churned"
                ]
            )

            # 4. Load tickets
            tickets = read_csv(
                CLEAN_DIR / "tickets.csv"
            )

            for row in tickets:
                if row["resolution_hours"] == "":
                    row["resolution_hours"] = None

            insert_rows(
                con,
                "tickets",
                tickets,
                [
                    "ticket_id",
                    "subscriber_id",
                    "created_at",
                    "category",
                    "channel",
                    "priority",
                    "city",
                    "agent_id",
                    "resolution_hours",
                    "text"
                ]
            )

            # 5. Load monthly usage
            usage = read_csv(
                CLEAN_DIR / "monthly_usage.csv"
            )

            insert_rows(
                con,
                "monthly_usage",
                usage,
                [
                    "subscriber_id",
                    "month",
                    "data_gb"
                ]
            )

            # Check foreign key integrity
            errors = con.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

            assert not errors, errors

        # Count records in each table
        tables = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage"
        ]

        counts = []

        for table in tables:
            count = con.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            counts.append({
                "table": table,
                "rows": count
            })

        # Save database counts
        with open(
            OUTPUT_DIR / "db_counts.csv",
            "w",
            encoding="utf-8",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=["table", "rows"]
            )

            writer.writeheader()
            writer.writerows(counts)

        print("\nDATABASE CREATED SUCCESSFULLY")
        print("=" * 45)

        for row in counts:
            print(
                f"{row['table']:<20}"
                f"{row['rows']:>8}"
            )

        print("=" * 45)
        print("Database: data/care.db")
        print("Report: outputs/db_counts.csv")
        print("Foreign key integrity: PASSED")

    finally:
        con.close()


if __name__ == "__main__":
    build_database()
