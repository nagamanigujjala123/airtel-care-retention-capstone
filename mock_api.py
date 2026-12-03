"""In-memory mock of the paginated, rate-limited ticket service.

The real service (and this stand-in) requires a bearer token, paginates with
``page``/``per_page``, occasionally answers 429 with a ``Retry-After`` header,
and can time out.  The mock is deterministic so the ingest report is stable.
"""
import json
import os

import requests


class MockResponse:
    """Small stand-in for ``requests.Response`` with the attributes we use."""

    def __init__(self, status_code, payload, headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._payload = payload

    @property
    def ok(self):
        return 200 <= self.status_code < 300

    def json(self):
        return self._payload


class MockTicketAPI:
    def __init__(self, data_path=None, per_page=50, retry_after=1):
        if data_path is None:
            data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "data", "ticket_store.json")
        with open(data_path, encoding="utf-8") as f:
            self._tickets = json.load(f)
        self.default_per_page = per_page
        self.retry_after = retry_after
        self.calls = 0
        self._attempts = {}

    @staticmethod
    def _authorized(headers):
        value = (headers or {}).get("Authorization")
        return isinstance(value, str) and value.startswith("Bearer ") and len(value) > len("Bearer ")

    def get(self, page=1, per_page=None, headers=None):
        self.calls += 1
        if not self._authorized(headers):
            return MockResponse(401, {"error": "missing or invalid bearer token"})

        per_page = per_page or self.default_per_page
        if page < 1 or per_page < 1:
            return MockResponse(400, {"error": "invalid pagination"})

        attempt = self._attempts.get(page, 0) + 1
        self._attempts[page] = attempt

        # Simulate a flaky service: the first attempt at page 1 times out and
        # the first attempt at page 2 is rate limited.  Retries succeed.
        if attempt == 1:
            if page == 1:
                raise requests.exceptions.Timeout("simulated timeout on page 1")
            if page == 2:
                return MockResponse(429, {"error": "rate limited"},
                                    {"Retry-After": str(self.retry_after)})

        # Deliberate one-record overlap between pages, like a sloppy paginator;
        # the ingest script's dedupe step is what makes the result correct.
        start = (page - 1) * (per_page - 1)
        if start >= len(self._tickets):
            return MockResponse(200, [])
        return MockResponse(200, self._tickets[start:start + per_page])
