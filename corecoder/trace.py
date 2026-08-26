"""Agent execution tracing - lightweight JSONL recorder.

Phase 0.1 of the CoreCoder Harness Upgrade (hardening). Records one
structured, append-only event stream per user task covering the full execution
chain, including sub-agents:

    Agent(main) -> LLM -> Scheduler -> Tool -> Approval -> Context Compression
        `-> AgentTool -> Agent(sub) -> LLM -> Tool -> ...

Design rules:

- ``TraceRecorder()`` / ``TraceRecorder(None)`` is a fully disabled no-op.
- Every event carries its own ``schema_version`` (currently "1.0") and
  ``trace_id``; sub-agents share the parent's ``trace_id`` but have their own
  ``agent_id`` (plus ``parent_agent_id`` / ``parent_tool_call_id``).
- Writes are serialized under a lock and ``seq`` is strictly increasing.
- Recording failures are swallowed: tracing must never break the agent loop.
- Privacy-first by default: content (user input, tool output, bash commands,
  edit/write payloads) is never recorded - only sha256 hashes and an allowlist
  of safe scalar metadata. Set ``CORECODER_TRACE_CONTENT=1`` to opt in to
  redacted previews (max 2 KB); bash command text stays hash-only.
- :func:`summarize_trace` is the stable aggregation interface for the Eval
  Harness. When no data was collected (missing/empty file) ``metrics_available``
  is False and process metrics are ``None`` - never faked as 0.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Current trace schema version. Every serialized event carries this.
SCHEMA_VERSION = "1.0"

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

    @staticmethod
    def content_hash(content: str) -> str:
        """Hash of arbitrary content (user input / tool output)."""
        return "sha256:" + hashlib.sha256(content.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Safe tool-argument allowlist (privacy-first: whitelist beats redact-everything)
# ---------------------------------------------------------------------------

# Only these argument keys may be recorded verbatim, per tool. Everything else
# (edit old_string/new_string, write content, bash command, MCP payloads,
# agent task text, ...) is treated as sensitive and never dumped.
_SAFE_TOOL_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "read_file": ("file_path",),
    "edit_file": ("file_path",),
    "write_file": ("file_path",),
    "glob": ("path",),
    "grep": ("path",),
    "agent": ("mode", "action"),
    "bash": (),  # command handled separately via command_hash
}


def safe_tool_metadata(tool_name: str, arguments: dict) -> dict:
    """Extract the safe scalar metadata for one tool call.

    Unknown tools default to an empty allowlist (treat everything as
    sensitive). Bash additionally gets a ``command_hash``.
    """
    keys = _SAFE_TOOL_ARGUMENTS.get(tool_name, ())
    meta = {
        key: arguments[key]
        for key in keys
        if key in arguments and isinstance(arguments[key], (str, int, float, bool))
    }
    if tool_name == "bash" and isinstance(arguments.get("command"), str):
        meta["command_hash"] = TraceRedactor.command_hash(arguments["command"])
    return meta


# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------

@dataclass
class TraceEvent:
    """One generic trace event.

    Fields not relevant to an event are None and are omitted from the
    serialized JSON line. ``schema_version`` and ``trace_id`` are always
    present on every event.
    """

    trace_id: str
    seq: int
    timestamp: float
    round: int
    event: str
    schema_version: str = SCHEMA_VERSION
    agent_id: str | None = None
    parent_agent_id: str | None = None
    parent_tool_call_id: str | None = None
    model: str | None = None
    purpose: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_cache_hit_tokens: int | None = None
    prompt_cache_miss_tokens: int | None = None
    cost_usd: float | None = None
    cost_estimation_mode: str | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_args_hash: str | None = None
    command_hash: str | None = None
    status: str | None = None
    error_category: str | None = None
    input_len: int | None = None
    input_hash: str | None = None
    input_preview: str | None = None
    output_len: int | None = None
    output_hash: str | None = None
    output_preview: str | None = None
    metadata: dict | None = None

    def to_dict(self) -> dict:
        payload: dict = {
            "schema_version": self.schema_version,
            "trace_id": self.trace_id,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "round": self.round,
            "event": self.event,
        }
        for name in (
            "agent_id",
            "parent_agent_id",
            "parent_tool_call_id",
            "model",
            "purpose",
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "prompt_cache_hit_tokens",
            "prompt_cache_miss_tokens",
            "cost_usd",
            "cost_estimation_mode",
            "tool_call_id",
            "tool_name",
            "tool_args_hash",
            "command_hash",
            "status",
            "error_category",
            "input_len",
            "input_hash",
            "input_preview",
            "output_len",
            "output_hash",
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

    Content policy: by default only hashes + safe metadata are recorded.
    Set ``content_enabled=True`` (or env ``CORECODER_TRACE_CONTENT=1``) to also
    record redacted previews. The recorder only *allows* previews; callers
    (Agent/LLM) decide whether to pass them.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        max_preview: int = 2048,
        content_enabled: bool | None = None,
    ):
        self.max_preview = max_preview
        if content_enabled is None:
            content_enabled = os.getenv("CORECODER_TRACE_CONTENT") == "1"
        self.content_enabled = content_enabled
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
                    "schema_version": SCHEMA_VERSION,
                    "trace_id": self.trace_id,
                    "seq": 0,
                    "timestamp": time.time(),
                    "round": 0,
                    "event": "trace_start",
                    "metadata": {
                        "path": str(self._path),
                        "content_enabled": self.content_enabled,
                    },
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
        agent_id: str | None = None,
        parent_agent_id: str | None = None,
        parent_tool_call_id: str | None = None,
        model: str | None = None,
        purpose: str | None = None,
        latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        prompt_cache_hit_tokens: int | None = None,
        prompt_cache_miss_tokens: int | None = None,
        cost_usd: float | None = None,
        cost_estimation_mode: str | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        tool_args_hash: str | None = None,
        command_hash: str | None = None,
        status: str | None = None,
        error_category: str | None = None,
        input_len: int | None = None,
        input_hash: str | None = None,
        input_preview: str | None = None,
        output_len: int | None = None,
        output_hash: str | None = None,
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
                    agent_id=agent_id,
                    parent_agent_id=parent_agent_id,
                    parent_tool_call_id=parent_tool_call_id,
                    model=model,
                    purpose=purpose,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    prompt_cache_hit_tokens=prompt_cache_hit_tokens,
                    prompt_cache_miss_tokens=prompt_cache_miss_tokens,
                    cost_usd=cost_usd,
                    cost_estimation_mode=cost_estimation_mode,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    tool_args_hash=tool_args_hash,
                    command_hash=command_hash,
                    status=status,
                    error_category=error_category,
                    input_len=input_len,
                    input_hash=input_hash,
                    input_preview=input_preview,
                    output_len=output_len,
                    output_hash=output_hash,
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

def _empty_summary(trace_id: str | None, malformed: int = 0) -> dict:
    """Summary for a trace where no data was collected.

    Process metrics are None (unknown), never faked as 0, so "no data" cannot
    be misread as "zero real calls/tokens".
    """
    return {
        "events": 0,
        "rounds": 0,
        "trace_id": trace_id,
        "schema_version": None,
        "trace_complete": False,
        "metrics_available": False,
        "llm_calls": None,
        "tool_calls": None,
        "tool_calls_by_name": None,
        "reasoning_llm_calls": None,
        "summary_llm_calls": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "prompt_cache_hit_tokens": None,
        "prompt_cache_miss_tokens": None,
        "cache_hit_rate": None,
        "estimated_cost": None,
        "cost_estimation_mode": "unavailable",
        "llm_latency_ms": None,
        "tool_latency_ms": None,
        "retry_count": None,
        "compression_count": None,
        "compression_by_layer": None,
        "approval_count": None,
        "parallel_batches": None,
        "serial_batches": None,
        "read_file_calls": None,
        "unique_files_read": None,
        "repeat_file_reads": None,
        "repeat_read_ratio": None,
        "memory_enabled": False,
        "memory_update_count": 0,
        "memory_extract_failures": 0,
        "memory_peak_estimated_tokens": None,
        # tool disclosure telemetry (numbers only, no prompt text)
        "tool_disclosure_mode": "all",
        "mcp_registry_tool_count": None,
        "mcp_top_k": None,
        "mcp_working_set_max": None,
        "mcp_fast_path_all": None,
        "mcp_initial_selected_count": None,
        "tool_search_calls": 0,
        "tool_search_results_total": 0,
        "tool_search_misses": 0,
        "mcp_tools_activated": 0,
        "mcp_initial_retrieval_count": 0,
        "legacy_total_search_operations": 0,
        "mcp_working_set_peak": None,
        "mcp_active_tool_count_peak": None,
        "per_agent": None,
        "errors": {"count": 0, "by_category": {}, "first": []},
        "trace_id_conflict": False,
        "malformed_lines": malformed,
    }


def _cache_hit_rate(hit_tokens: int, miss_tokens: int) -> float | None:
    """Cache hit rate over total input tokens; None when denominator is 0."""
    total = hit_tokens + miss_tokens
    if total <= 0:
        return None
    return round(hit_tokens / total, 4)


def _merge_cost_modes(modes: set[str]) -> str:
    """Merge per-call cost estimation modes into one task-level mode.

    All calls exact -> "exact"; anything partially computable -> "upper_bound";
    nothing computable -> "unavailable". Unknown never becomes exact.
    """
    if not modes:
        return "unavailable"
    if modes == {"exact"}:
        return "exact"
    if modes == {"unavailable"}:
        return "unavailable"
    return "upper_bound"


def _normalize_read_path(path: str) -> str:
    """Normalize a file_path for internal dedup only.

    Handles "./foo.py" vs "foo.py" vs "a/../foo.py". Never resolves to an
    absolute machine path and is never emitted into reports.
    """
    return os.path.normpath(path.replace("\\", "/"))


def summarize_trace(path: str | Path) -> dict:
    """Aggregate a trace file into eval-friendly metrics.

    Pure stdlib function (no terminal UI, no Rich). Malformed lines are
    skipped and counted in ``malformed_lines``.

    - Missing or empty file -> ``metrics_available=False`` with None metrics.
    - Present trace without ``agent_end`` -> ``trace_complete=False``.
    - Totals include every agent in the trace (main + sub-agents);
      ``per_agent`` breaks llm/tool calls down by ``agent_id``.
    """
    path = Path(path)
    if not path.exists():
        return _empty_summary(None)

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

    if not events:
        return _empty_summary(None, malformed)

    trace_id = events[0].get("trace_id")
    trace_ids = {ev.get("trace_id") for ev in events if ev.get("trace_id")}
    schema_version = events[0].get("schema_version") or "unknown"
    # Completeness and availability are defined on the ROOT agent ("main")
    # only: a sub-agent finishing must never mark the whole task trace
    # complete, and a trace without a root agent_start has no usable metrics.
    main_start = any(
        ev.get("event") == "agent_start" and ev.get("agent_id") == "main"
        for ev in events
    )
    main_end = any(
        ev.get("event") == "agent_end" and ev.get("agent_id") == "main"
        for ev in events
    )
    # memory telemetry (numbers only)
    memory_enabled = False
    for ev in events:
        if ev.get("event") == "agent_start":
            memory_enabled = bool(ev.get("metadata", {}).get("memory_enabled", False))
            break
    memory_update_count = sum(1 for ev in events if ev.get("event") == "memory_update")
    memory_extract_failures = sum(
        1 for ev in events if ev.get("event") == "memory_extract_failure"
    )
    memory_peak_estimated_tokens = max(
        (
            int((ev.get("metadata") or {}).get("memory_estimated_tokens") or 0)
            for ev in events if ev.get("event") == "memory_update"
        ),
        default=0,
    )
    # tool disclosure telemetry (numbers only, never prompt/query text)
    disclosure = {}
    for ev in events:
        if ev.get("event") == "agent_start":
            disclosure = ev.get("metadata") or {}
            break
    tool_disclosure_mode = str(
        disclosure.get("tool_disclosure_mode", "all")
    )
    mcp_registry_tool_count = disclosure.get("mcp_registry_tool_count")
    mcp_top_k = disclosure.get("mcp_top_k")
    mcp_working_set_max = disclosure.get("mcp_working_set_max")
    mcp_fast_path_all = disclosure.get("mcp_fast_path_all")
    mcp_initial_selected_count = disclosure.get("mcp_initial_selected_count")
    tool_search_calls = 0
    tool_search_results_total = 0
    tool_search_misses = 0
    mcp_tools_activated = 0
    mcp_initial_retrieval_count = 0
    legacy_total_search_operations = 0
    working_set_sizes: list[int] = []
    for ev in events:
        if ev.get("event") != "tool_search":
            continue
        meta = ev.get("metadata") or {}
        legacy_total_search_operations += 1
        if meta.get("source") == "initial_retrieval":
            # Internal initial Top-K seeding is NOT a model tool call: it is
            # reported separately so tool_search_calls only counts real
            # search_tools executions.
            mcp_initial_retrieval_count += 1
            continue
        # search_tools executions (legacy events without a source are
        # treated as search_tools for backward compatibility).
        tool_search_calls += 1
        tool_search_results_total += int(meta.get("result_count") or 0)
        tool_search_misses += int(bool(meta.get("miss")))
        mcp_tools_activated += int(meta.get("activated_count") or 0)
    for ev in events:
        if ev.get("event") != "working_set_update":
            continue
        size = int((ev.get("metadata") or {}).get("mcp_active_count") or 0)
        working_set_sizes.append(size)
    mcp_working_set_peak = max(working_set_sizes) if working_set_sizes else None
    if tool_disclosure_mode == "progressive":
        # Peak MCP tools exposed to the model == peak working-set size.
        mcp_active_tool_count_peak = mcp_working_set_peak
    else:
        # ALL mode: every MCP tool is always active.
        mcp_active_tool_count_peak = mcp_registry_tool_count
    if not main_start:
        # Events exist (e.g. only trace_start / llm_end / sub-agent events) but
        # no root agent run was recorded: metrics are unknown, never fake 0.
        skeleton = _empty_summary(trace_id, malformed)
        skeleton["trace_id"] = trace_id
        skeleton["schema_version"] = schema_version
        return skeleton

    tool_counts: Counter[str] = Counter()
    compression_layers: Counter[str] = Counter()
    error_categories: Counter[str] = Counter()
    first_errors: list[dict] = []
    per_agent_calls: Counter[str] = Counter()
    per_agent_tools: Counter[str] = Counter()
    read_paths: list[str] = []

    llm_calls = 0
    reasoning_llm_calls = 0
    summary_llm_calls = 0
    tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    prompt_cache_hit_tokens = 0
    prompt_cache_miss_tokens = 0
    cost_total = 0.0
    cost_known = False
    cost_modes: set[str] = set()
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
        agent = ev.get("agent_id") or "main"  # legacy traces: all main
        if event == "llm_end":
            llm_calls += 1
            per_agent_calls[agent] += 1
            purpose = ev.get("purpose")
            if purpose == "agent_reasoning":
                reasoning_llm_calls += 1
            elif purpose == "context_summary":
                summary_llm_calls += 1
            prompt_tokens += int(ev.get("prompt_tokens") or 0)
            completion_tokens += int(ev.get("completion_tokens") or 0)
            prompt_cache_hit_tokens += int(ev.get("prompt_cache_hit_tokens") or 0)
            prompt_cache_miss_tokens += int(ev.get("prompt_cache_miss_tokens") or 0)
            cost = ev.get("cost_usd")
            if cost is not None:
                cost_total += float(cost)
                cost_known = True
            mode = ev.get("cost_estimation_mode")
            if mode is not None:
                cost_modes.add(mode)
            llm_latency += float(ev.get("latency_ms") or 0.0)
        elif event == "tool_end":
            tool_calls += 1
            per_agent_tools[agent] += 1
            tool_counts[str(ev.get("tool_name") or "?")] += 1
            tool_latency += float(ev.get("latency_ms") or 0.0)
        elif event == "tool_start" and ev.get("tool_name") == "read_file":
            safe = (ev.get("metadata") or {}).get("safe_args") or {}
            file_path = safe.get("file_path")
            if isinstance(file_path, str) and file_path:
                read_paths.append(_normalize_read_path(file_path))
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

    per_agent = {
        agent_id: {
            "llm_calls": per_agent_calls[agent_id],
            "tool_calls": per_agent_tools[agent_id],
        }
        for agent_id in sorted(set(per_agent_calls) | set(per_agent_tools))
    }

    read_file_calls = len(read_paths)
    unique_files_read = len(set(read_paths))
    repeat_file_reads = read_file_calls - unique_files_read
    repeat_read_ratio = (
        round(repeat_file_reads / read_file_calls, 4) if read_file_calls else None
    )

    return {
        "events": len(events),
        "rounds": rounds,
        "trace_id": trace_id,
        "schema_version": schema_version,
        "trace_complete": main_start and main_end,
        "metrics_available": True,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "tool_calls_by_name": dict(tool_counts),
        "reasoning_llm_calls": reasoning_llm_calls,
        "summary_llm_calls": summary_llm_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_cache_hit_tokens": prompt_cache_hit_tokens,
        "prompt_cache_miss_tokens": prompt_cache_miss_tokens,
        "cache_hit_rate": _cache_hit_rate(
            prompt_cache_hit_tokens, prompt_cache_miss_tokens
        ),
        "estimated_cost": round(cost_total, 6) if cost_known else None,
        "cost_estimation_mode": _merge_cost_modes(cost_modes),
        "llm_latency_ms": round(llm_latency, 1),
        "tool_latency_ms": round(tool_latency, 1),
        "retry_count": retry_count,
        "compression_count": compression_count,
        "compression_by_layer": dict(compression_layers),
        "approval_count": approval_count,
        "parallel_batches": parallel_batches,
        "serial_batches": serial_batches,
        "read_file_calls": read_file_calls,
        "unique_files_read": unique_files_read,
        "repeat_file_reads": repeat_file_reads,
        "repeat_read_ratio": repeat_read_ratio,
        "memory_enabled": memory_enabled,
        "memory_update_count": memory_update_count,
        "memory_extract_failures": memory_extract_failures,
        "memory_peak_estimated_tokens": (
            memory_peak_estimated_tokens if memory_enabled else None
        ),
        "tool_disclosure_mode": tool_disclosure_mode,
        "mcp_registry_tool_count": mcp_registry_tool_count,
        "mcp_top_k": mcp_top_k,
        "mcp_working_set_max": mcp_working_set_max,
        "mcp_fast_path_all": mcp_fast_path_all,
        "mcp_initial_selected_count": mcp_initial_selected_count,
        "tool_search_calls": tool_search_calls,
        "tool_search_results_total": tool_search_results_total,
        "tool_search_misses": tool_search_misses,
        "mcp_tools_activated": mcp_tools_activated,
        "mcp_initial_retrieval_count": mcp_initial_retrieval_count,
        "legacy_total_search_operations": legacy_total_search_operations,
        "mcp_working_set_peak": mcp_working_set_peak,
        "mcp_active_tool_count_peak": mcp_active_tool_count_peak,
        "per_agent": per_agent,
        "errors": {
            "count": sum(error_categories.values()),
            "by_category": dict(error_categories),
            "first": first_errors,
        },
        "trace_id_conflict": len(trace_ids) > 1,
        "malformed_lines": malformed,
    }


__all__ = [
    "SCHEMA_VERSION",
    "TraceEvent",
    "TraceRecorder",
    "TraceRedactor",
    "classify_tool_result",
    "safe_tool_metadata",
    "summarize_trace",
]
