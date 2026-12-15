
import os
import time
import json
from pathlib import Path

import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []
    page = 1
    failures = 0

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    def retry(delay=None):
        nonlocal failures

        failures += 1

        if failures >= 5:
            raise RuntimeError(
                f"Five consecutive failures on page {page}"
            )

        if delay is None:
            delay = 2 ** (failures - 1)

        stats["simulated_wait_seconds"] += delay
        sleep(delay)

    while True:
        stats["api_calls"] += 1

        try:
            response = api.get(
                page=page,
                per_page=per_page,
                headers=headers,
            )

        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            retry()
            continue

        status = response.status_code

        if status in (400, 401):
            raise RuntimeError(f"HTTP {status}")

        if status == 429:
            stats["rate_limited_429"] += 1

            retry_after = response.headers.get("Retry-After")

            delay = (
                int(retry_after)
                if retry_after is not None
                else None
            )

            retry(delay)
            continue

        if status != 200:
            raise RuntimeError(f"Unexpected HTTP {status}")

        failures = 0
        batch = response.json()

        if not batch:
            break

        rows.extend(batch)
        stats["pages_with_data"] += 1
        page += 1

    stats["raw_rows_fetched"] = len(rows)

    seen = set()
    unique_rows = []

    for row in rows:
        ticket_id = row["ticket_id"]

        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)

    return unique_rows, stats


def check_auth_failure():
    api = MockTicketAPI()

    # Remove the header to test unauthorized access
    class NoAuthAPI:
        def get(self, page=1, per_page=50, headers=None):
            return api.get(
                page=page,
                per_page=per_page,
                headers=None,
            )

    try:
        fetch_all(NoAuthAPI(), sleep=lambda s: None)

    except RuntimeError as error:
        if str(error) != "HTTP 401":
            raise

        return 401, api.calls > 1

    raise AssertionError("Expected HTTP 401")


def main():
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None,
    )

    status, retried = check_auth_failure()

    stats["auth_failure_status"] = status
    stats["auth_failure_retried"] = retried

    Path("outputs").mkdir(exist_ok=True)

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(stats, file, indent=4)

    print(json.dumps(stats, indent=4))


if __name__ == "__main__":
    main()
