"""Report handler: builds an operational report from the effective config."""

from collections import Counter, defaultdict


def build_report(cfg: dict) -> dict:
    """Aggregate a small report over the configured endpoint and retries."""
    endpoint = cfg.get("endpoint", "unknown")
    retries = _as_int(cfg.get("retries"), 3)
    timeout = _as_int(cfg.get("timeout"), 5)

    summary = {
        "endpoint": endpoint,
        "retries": retries,
        "timeout": timeout,
        "status": "healthy" if retries >= 3 else "degraded",
    }
    return summary


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def classify_requests(rows):
    """Group request rows by outcome; purely illustrative logic."""
    buckets = defaultdict(int)
    for row in rows:
        buckets[row.get("outcome", "unknown")] += 1
    return dict(sorted(buckets.items()))
