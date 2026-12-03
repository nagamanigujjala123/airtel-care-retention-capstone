"""Part A: fetch every ticket from the paginated, rate-limited service."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5


class HttpError(RuntimeError):
    """A fatal HTTP response that must not be retried."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def _auth_headers():
    token = os.environ.get("CARE_API_TOKEN") or "demo-key"     # never printed or logged
    return {"Authorization": "Bearer " + token}


def _retry_delay(resp, failures):
    """Honour a numeric Retry-After header, else use exponential backoff."""
    retry_after = (resp.headers or {}).get("Retry-After")       # exact key, as the brief says
    if retry_after is not None:
        try:
            return max(0, int(float(retry_after)))
        except (TypeError, ValueError, OverflowError):
            pass                                                # malformed header: fall back
    return 2 ** (failures - 1)                                  # 1, 2, 4, ...


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    if per_page < 1:
        raise ValueError("per_page must be positive")
    if headers is None:
        headers = _auth_headers()
    rows, page, failures = [], 1, 0                             # failures = consecutive, on this page
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0}
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.RequestException:            # timeouts, refused connections, ...
            stats["timeouts"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("%d consecutive failures on page %d"
                                   % (MAX_CONSECUTIVE_FAILURES, page))
            wait = 2 ** (failures - 1)                          # 1, 2, 4, ...
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue
        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("%d consecutive failures on page %d"
                                   % (MAX_CONSECUTIVE_FAILURES, page))
            wait = _retry_delay(resp, failures)
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue
        if resp.status_code in (400, 401):
            raise HttpError(resp.status_code,
                            "HTTP %d: request rejected, not retrying" % resp.status_code)
        if not resp.ok:
            raise HttpError(resp.status_code, "HTTP %d" % resp.status_code)
        failures = 0
        data = resp.json()
        if not data:                                            # the empty page counts as a call
            break
        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1
    return rows, stats


def dedupe(rows):
    seen, unique = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            unique.append(r)
    return unique


def auth_probe():
    """Send one request with no auth header through fetch_all: expect 401 and no retry."""
    api = MockTicketAPI()
    status = None
    try:
        fetch_all(api, per_page=50, sleep=lambda s: None, headers={})
    except HttpError as exc:
        status = exc.status_code                                # do not retry
    return status, api.calls > 1


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = dedupe(rows)
    status, retried = auth_probe()
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique),
              "duplicates_removed": len(rows) - len(unique), **stats,
              "auth_failure_status": status, "auth_failure_retried": retried}
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()