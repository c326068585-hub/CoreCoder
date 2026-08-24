"""Agent execution tracing - lightweight JSONL recorder.

Phase 0 of the CoreCoder Harness Upgrade. Records one structured, append-only
event stream per agent session covering the full execution chain:

    Agent -> LLM -> Scheduler -> Tool -> Approval -> Context Compression

Format: one JSON object per line (JSONL). Design rules:

- ``TraceRecorder()`` / ``TraceRecorder(None)`` is a fully disabled no-op;
  ``record()`` returns immediately and creates no file.
- Writes are serialized under a lock and ``seq`` is assigned inside the lock,
  so it is strictly increasing across all threads.
- Recording failures are swallowed: tracing must never break the agent loop.
- Credentials (API keys, ``api_key=``, ``password=``, tokens, Authorization
  headers) are masked by :class:`TraceRedactor`; bash command text is never
  recorded, only a sha256 hash.
- :func:`summarize_trace` is the stable, stdlib-only aggregation interface
  that the Eval Harness (Phase 1) will consume.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

# Order matters: bare sk- tokens first, then labeled credentials. ``bearer``
# must run before ``authorization`` so "authorization: Bearer xyz" masks the
# token, not just the word "Bearer".
_SECRET_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(bearer\s+)\S+", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[=:]\s*)\S+", re.IGNORECASE),
    re.compile(r"(password\s*[=:]\s*)\S+", re.IGNORECASE),
    re.compile(r"(token\s*[=:]\s*)\S+", re.IGNORECASE),
    re.compile(r"(secret\s*[=:]\s*)\S+", re.IGNORECASE),
    re.compile(r"(authorization\s*[=:]\s*)\S+", re.IGNORECASE),
)


class TraceRedactor:
    """Scrub credentials from anything that could reach a trace file.

    API keys, Authorization headers and full environment variables must never
    appear in a trace. Values are masked in place; labels keep their names so
    output stays readable (``api_key=***``).
    """

    _REDACTED = "***"

    @classmethod
    def redact_text(cls, value: str) -> str:
        text = value
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub(cls._replace, text)
        return text

    @classmethod
    def _replace(cls, match: "re.Match[str]") -> str:
        if match.lastindex is not None:
            # labeled credential: keep the label, mask the value
            return match.group(1) + cls._REDACTED
        return cls._REDACTED

    @staticmethod
    def args_hash(arguments: dict) -> str:
        """Stable sha256 of canonicalized tool arguments."""
        canonical = json.dumps(
            arguments, sort_keys=True, ensure_ascii=False, default=str
        )
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def command_hash(command: str) -> str:
        """Hash of a shell command; the raw command must never be recorded."""
        return "sha256:" + hashlib.sha256(command.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------

@dataclass
class TraceEvent:
    """One generic trace event. Fields not relevant to an event are None and
    are omitted from the serialized JSON line."""

    trace_id: str
    seq: int
    timestamp: float
    round: int
    event: str
    model: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_args_hash: str | None = None
    status: str | None = None
    error_category: str | None = None
    output_len: int | None = None
    output_preview: str | None = None
    metadata: dict | None = None

    def to_dict(self) -> dict:
        payload: dict = {
            "trace_id": self.trace_id,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "round": self.round,
            "event": self.event,
        }
        for name in (
            "model",
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "cost_usd",
            "tool_call_id",
            "tool_name",
            "tool_args_hash",
            "status",
            "error_category",
            "output_len",
            "output_preview",
            "metadata",
        ):
            value = getattr(self, name)
            if value is not None:
                payload[name] = value
        return payload


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------

class TraceRecorder:
    """Append-only JSONL event recorder for one agent session.

    ``path=None`` creates a disabled no-op recorder. When enabled, a
    ``trace_start`` event with seq 0 is written immediately.
    """

    def __init__(self, path: Path | str | None = None, max_preview: int = 2048):
        self.max_preview = max_preview
        self.trace_id = f"trace_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        self._lock = threading.Lock()
        self._file = None
        self._seq = 0
        self._path: Path | None = None
        if path is not None:
            self._path = Path(path)
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._file = self._path.open("a", encoding="utf-8")
            except OSError as exc:  # never let a trace failure take down the agent
                print(
                    f"[trace] warning: cannot open {self._path}: {exc}",
                    file=sys.stderr,
                )
                self._file = None
            else:
                self._write({
                    "trace_id": self.trace_id,
                    "seq": 0,
                    "timestamp": time.time(),
                    "round": 0,
                    "event": "trace_start",
                    "metadata": {"path": str(self._path)},
                })

    @classmethod
    def null(cls) -> "TraceRecorder":
        return cls(None)

    @property
    def enabled(self) -> bool:
        return self._file is not None

    def record(
        self,
        event: str,
        *,
        round: int = 0,
        model: str | None = None,
        latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost_usd: float | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        tool_args_hash: str | None = None,
        status: str | None = None,
        error_category: str | None = None,
        output_len: int | None = None,
        output_preview: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        """Append one event. No-op when disabled; never raises."""
        if self._file is None:
            return
        try:
            with self._lock:
                self._seq += 1
                self._write(TraceEvent(
                    trace_id=self.trace_id,
                    seq=self._seq,
                    timestamp=time.time(),
                    round=round or 0,
                    event=event,
                    model=model,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    tool_args_hash=tool_args_hash,
                    status=status,
                    error_category=error_category,
                    output_len=output_len,
                    output_preview=output_preview,
                    metadata=metadata,
                ).to_dict())
        except Exception:
            pass  # tracing must never break the agent loop

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except Exception:
                pass
            finally:
                self._file = None

    def _write(self, payload: dict) -> None:
        self._file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._file.flush()


# ---------------------------------------------------------------------------
# Tool result classification
# ---------------------------------------------------------------------------

def classify_tool_result(result: str) -> tuple[str, str | None]:
    """Map a tool result string to ``(status, error_category)``.

    Phase 0 classifies the existing string-based tool results; a later phase
    will replace this with structured execution results.
    """
    if result.startswith("Error: unknown tool"):
        return ("error", "unknown_tool")
    if result.startswith("Error: bad arguments"):
        return ("error", "bad_args")
    if result.startswith("Blocked:"):
        return ("blocked", "approval_blocked")
    if result.startswith("User denied:"):
        return ("denied", "approval_denied")
    if result.startswith("Error executing"):
        return ("error", "exec_error")
    if result.startswith("Sub-agent error:"):
        return ("error", "subagent_error")
    if result.startswith("Error") or result.startswith("Invalid regex"):
        return ("error", "tool_error")
    return ("ok", None)


# ---------------------------------------------------------------------------
# Aggregation (stable interface for the Eval Harness)
# ---------------------------------------------------------------------------

def summarize_trace(path: str | Path) -> dict:
    """Aggregate a trace file into eval-friendly metrics.

    Pure stdlib function (no terminal UI, no Rich). Malformed lines are
    skipped and counted in ``malformed_lines``. Raises ``FileNotFoundError``
    when the file does not exist.
    """
    events: list[dict] = []
    malformed = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                malformed += 1

    tool_counts: Counter[str] = Counter()
    compression_layers: Counter[str] = Counter()
    error_categories: Counter[str] = Counter()
    first_errors: list[dict] = []

    llm_calls = 0
    tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    cost_total = 0.0
    cost_known = False
    llm_latency = 0.0
    tool_latency = 0.0
    retry_count = 0
    compression_count = 0
    approval_count = 0
    parallel_batches = 0
    serial_batches = 0
    rounds = 0

    for ev in events:
        event = ev.get("event")
        rounds = max(rounds, int(ev.get("round") or 0))
        if event == "llm_end":
            llm_calls += 1
            prompt_tokens += int(ev.get("prompt_tokens") or 0)
            completion_tokens += int(ev.get("completion_tokens") or 0)
            cost = ev.get("cost_usd")
            if cost is not None:
                cost_total += float(cost)
                cost_known = True
            llm_latency += float(ev.get("latency_ms") or 0.0)
        elif event == "tool_end":
            tool_calls += 1
            tool_counts[str(ev.get("tool_name") or "?")] += 1
            tool_latency += float(ev.get("latency_ms") or 0.0)
        elif event == "llm_retry":
            retry_count += 1
        elif event == "context_compress":
            compression_count += 1
            meta = ev.get("metadata") or {}
            compression_layers[str(meta.get("layer", "unknown"))] += 1
        elif event == "approval":
            approval_count += 1
        elif event == "batch_end":
            meta = ev.get("metadata") or {}
            if meta.get("parallel"):
                parallel_batches += 1
            else:
                serial_batches += 1
        elif event == "error":
            category = str(ev.get("error_category") or "unknown")
            error_categories[category] += 1
            if len(first_errors) < 5:
                first_errors.append(ev)

    return {
        "events": len(events),
        "rounds": rounds,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "tool_calls_by_name": dict(tool_counts),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost": round(cost_total, 6) if cost_known else None,
        "llm_latency_ms": round(llm_latency, 1),
        "tool_latency_ms": round(tool_latency, 1),
        "retry_count": retry_count,
        "compression_count": compression_count,
        "compression_by_layer": dict(compression_layers),
        "approval_count": approval_count,
        "parallel_batches": parallel_batches,
        "serial_batches": serial_batches,
        "errors": {
            "count": sum(error_categories.values()),
            "by_category": dict(error_categories),
            "first": first_errors,
        },
        "malformed_lines": malformed,
    }


__all__ = [
    "TraceEvent",
    "TraceRecorder",
    "TraceRedactor",
    "classify_tool_result",
    "summarize_trace",
]
