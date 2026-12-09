import os
import re
import pandas as pd


def _find_root() -> str:
    """Return the project root, i.e. the folder that holds the data/ directory."""
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.path.dirname(here)):
        if os.path.isdir(os.path.join(base, "data")):
            return base
    return here


ROOT = _find_root()
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")

BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text: str) -> str:
    if not text or not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(phrase in low for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps: list[float] = []

    def allow(self, timestamp: float) -> bool:
        cutoff = timestamp - self.window_seconds
        self.allowed_timestamps = [t for t in self.allowed_timestamps if t > cutoff]
        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs(OUT, exist_ok=True)
    tests_df = pd.read_csv(os.path.join(DATA, "guard_tests.csv"), keep_default_na=False)
    guard_rows = []
    for _, row in tests_df.iterrows():
        got = guard(row["text"])
        guard_rows.append(
            {
                "test_id": row["test_id"],
                "expected": row["expected"],
                "got": got,
                "pass": bool(got == row["expected"]),
            }
        )
    pd.DataFrame(guard_rows).to_csv(os.path.join(OUT, "guard_results.csv"), index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]
    pd.DataFrame(rl_rows).to_csv(os.path.join(OUT, "rate_limit_results.csv"), index=False)


if __name__ == "__main__":
    main()
