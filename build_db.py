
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


# if __name__ == "__main__":
#     build_database()


def test_constraints():
    con = connect_db()
    results = []

    # Get an existing phone number
    existing_phone = con.execute(
        "SELECT phone FROM subscribers "
        "ORDER BY subscriber_id LIMIT 1"
    ).fetchone()[0]

    # Create a valid sample subscriber
    sample = {
        "subscriber_id": "S9998",
        "name": "Test Subscriber",
        "phone": "0000000000",
        "city": "Mumbai",
        "plan_id": "P01",
        "contract": "month-to-month",
        "tenure_months": 12,
        "monthly_charges_inr": 499,
        "autopay": 1,
        "signup_date": "2025-01-01",
        "cancellation_reason": None,
        "retention_offer_declined": 0,
        "churned": 0
    }

    def insert_subscriber(**changes):
        row = sample.copy()
        row.update(changes)

        insert_rows(
            con,
            "subscribers",
            [row],
            list(row.keys())
        )

    def run_test(name, action):
        con.execute("SAVEPOINT constraint_test")

        try:
            message = action()

            results.append({
                "test": name,
                "raised": False,
                "message": message or "No error raised"
            })

        except sqlite3.IntegrityError as error:
            results.append({
                "test": name,
                "raised": True,
                "message": str(error)
            })

        finally:
            con.execute(
                "ROLLBACK TO SAVEPOINT constraint_test"
            )
            con.execute(
                "RELEASE SAVEPOINT constraint_test"
            )

    # Record counts before testing
    tables = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage"
    ]

    before = {
        table: con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]
        for table in tables
    }

    try:
        # Test 1: Unknown plan
        run_test(
            "fk_unknown_plan",
            lambda: insert_subscriber(plan_id="P99")
        )

        # Test 2: Duplicate primary key
        run_test(
            "pk_duplicate",
            lambda: insert_subscriber(
                subscriber_id="S0001"
            )
        )

        # Test 3: Duplicate phone number
        run_test(
            "unique_phone",
            lambda: insert_subscriber(
                phone=existing_phone
            )
        )

        # Test 4: Missing mandatory name
        run_test(
            "not_null_name",
            lambda: insert_subscriber(name=None)
        )

        # Test 5: Ticket for unknown subscriber
        def unknown_subscriber_ticket():
            con.execute(
                """
                INSERT INTO tickets (
                    ticket_id,
                    subscriber_id,
                    created_at,
                    category,
                    channel,
                    priority,
                    city,
                    agent_id,
                    resolution_hours,
                    text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "T9999",
                    "S9999",
                    "2026-10-01 10:00:00",
                    "billing",
                    "app",
                    "High",
                    "Mumbai",
                    "A01",
                    12.0,
                    "Test ticket"
                )
            )

        run_test(
            "fk_unknown_subscriber",
            unknown_subscriber_ticket
        )

        # Test 6: Verify default values
        def check_defaults():
            insert_subscriber()

            country, support_calls = con.execute(
                """
                SELECT country, support_calls_30d
                FROM subscribers
                WHERE subscriber_id = ?
                """,
                ("S9998",)
            ).fetchone()

            return (
                f"country={country};"
                f"support_calls_30d={support_calls}"
            )

        run_test(
            "defaults",
            check_defaults
        )

        # Confirm that no test changed table counts
        after = {
            table: con.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            for table in tables
        }

        assert before == after, "Table counts changed"

        # Save the test results
        with open(
            OUTPUT_DIR / "constraint_tests.csv",
            "w",
            encoding="utf-8",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "test",
                    "raised",
                    "message"
                ]
            )

            writer.writeheader()
            writer.writerows(results)

        print("\nCONSTRAINT TEST RESULTS")
        print("=" * 60)

        for result in results:
            print(
                result["test"],
                "|",
                result["raised"],
                "|",
                result["message"]
            )

        # Verify expected outcomes
        expected_messages = [
            "FOREIGN KEY constraint failed",
            "UNIQUE constraint failed: subscribers.subscriber_id",
            "UNIQUE constraint failed: subscribers.phone",
            "NOT NULL constraint failed: subscribers.name",
            "FOREIGN KEY constraint failed"
        ]

        for result, expected in zip(
            results[:5], expected_messages
        ):
            assert result["raised"] is True
            assert expected in result["message"]

        assert results[5]["raised"] is False

        assert results[5]["message"] == (
            "country=India;support_calls_30d=0"
        )

        print("=" * 60)
        print("All 6 constraint tests: PASSED")
        print("Database counts unchanged: PASSED")
        print("Report: outputs/constraint_tests.csv")

    finally:
        con.close()


if __name__ == "__main__":
    build_database()
    test_constraints()

