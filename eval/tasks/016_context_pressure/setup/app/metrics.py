"""Request metrics aggregation (unrelated to the config bug)."""

import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class RequestMetrics:
    window_seconds: int = 300
    _samples: deque = field(default_factory=lambda: deque())

    def record(self, status: int, latency_ms: float) -> None:
        now = time.time()
        self._samples.append((now, status, latency_ms))
        cutoff = now - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def count(self) -> int:
        return len(self._samples)

    def error_rate(self) -> float:
        if not self._samples:
            return 0.0
        errors = sum(1 for _, status, _ in self._samples if status >= 500)
        return round(errors / len(self._samples), 4)

    def avg_latency_ms(self) -> float:
        if not self._samples:
            return 0.0
        return round(
            sum(latency for _, _, latency in self._samples) / len(self._samples), 2
        )

    def p95_latency_ms(self) -> float:
        if not self._samples:
            return 0.0
        ordered = sorted(latency for _, _, latency in self._samples)
        index = int(len(ordered) * 0.95)
        return ordered[min(index, len(ordered) - 1)]

    def summary(self) -> dict:
        return {
            "count": self.count(),
            "error_rate": self.error_rate(),
            "avg_latency_ms": self.avg_latency_ms(),
            "p95_latency_ms": self.p95_latency_ms(),
        }

    def histogram(self, buckets=(50, 100, 200, 500, 1000, 2000)) -> dict:
        """Latency histogram: bucket upper-bound ms -> count."""
        result = {bucket: 0 for bucket in buckets}
        result["inf"] = 0
        for _, _, latency in self._samples:
            placed = False
            for bucket in buckets:
                if latency <= bucket:
                    result[bucket] += 1
                    placed = True
                    break
            if not placed:
                result["inf"] += 1
        return result

    def reset(self) -> None:
        self._samples.clear()

    @classmethod
    def from_events(cls, events, window_seconds: int = 300) -> "RequestMetrics":
        metrics = cls(window_seconds=window_seconds)
        for status, latency in events:
            metrics.record(status, latency)
        return metrics


def summarize_bucket(labels, metrics: RequestMetrics) -> dict:
    payload = metrics.summary()
    payload["labels"] = dict(labels)
    return payload


def merge_metrics(primary: RequestMetrics, *others: RequestMetrics) -> RequestMetrics:
    merged = RequestMetrics()
    for metrics in (primary, *others):
        for sample in metrics._samples:
            merged.record(sample[1], sample[2])
    return merged
