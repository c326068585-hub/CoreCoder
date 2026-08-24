"""Audit handler: writes audit trail entries using the configured cache size."""


class AuditLog:
    def __init__(self, cfg: dict):
        self._capacity = _as_int(cfg.get("cache_size"), 128)
        self._entries = []

    def record(self, event: str, detail: str = "") -> None:
        self._entries.append({"event": event, "detail": detail})
        if len(self._entries) > self._capacity:
            self._entries = self._entries[-self._capacity:]

    def entries(self):
        return list(self._entries)

    def count(self) -> int:
        return len(self._entries)


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
