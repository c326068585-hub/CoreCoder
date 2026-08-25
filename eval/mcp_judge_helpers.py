"""Shared deterministic helpers for MCP eval task judges.

Judges are pure functions of (workdir, call_log, output_tail, trace_metrics);
these helpers read the call log, check required call sequences/arguments, and
build normalized structured results. No LLM is ever used to judge.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Built-in tools that count as "read the workspace" for hybrid tasks.
BUILTIN_READ_TOOLS = ("read_file", "grep", "glob")


def read_call_log(path: str | Path | None) -> list[dict]:
    """Read the JSONL call log; return only tool_call entries, in order."""
    if not path:
        return []
    entries = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("event") == "tool_call":
                    entries.append(entry)
    except OSError:
        return []
    return entries


def canonical_calls(log: list[dict]) -> list[str]:
    """Canonical tool names in call order."""
    return [entry["canonical_tool"] for entry in log]


def call_with(log: list[dict], canonical: str) -> dict | None:
    """Return the LAST call entry for a canonical tool, or None."""
    found = None
    for entry in log:
        if entry.get("canonical_tool") == canonical:
            found = entry
    return found


def require_calls(log: list[dict], canonicals: list[str]) -> tuple[bool, str]:
    """Require each canonical tool to appear (in order of first occurrence)."""
    seen = canonical_calls(log)
    position = 0
    for canonical in canonicals:
        if canonical not in seen:
            return False, f"missing required call: {canonical}"
        first = seen.index(canonical)
        if first < position:
            return False, f"call order violated: {canonical}"
        position = first
    return True, ""


def require_args(log: list[dict], canonical: str, **expected) -> tuple[bool, str]:
    """Require the last call to the canonical tool to carry every expected
    argument (key + exact value)."""
    entry = call_with(log, canonical)
    if entry is None:
        return False, f"missing required call: {canonical}"
    arguments = entry.get("arguments", {}) or {}
    for key, value in expected.items():
        if arguments.get(key) != value:
            return False, (
                f"{canonical} argument {key}={arguments.get(key)!r} != {value!r}"
            )
    return True, ""


def require_arg_contains(log: list[dict], canonical: str, key: str,
                         value: str) -> tuple[bool, str]:
    """Require the last call to the canonical tool to carry an argument whose
    string value contains ``value`` (for free-form fields like queries)."""
    entry = call_with(log, canonical)
    if entry is None:
        return False, f"missing required call: {canonical}"
    arguments = entry.get("arguments", {}) or {}
    actual = str(arguments.get(key, ""))
    if value not in actual:
        return False, (
            f"{canonical} argument {key}={actual!r} does not contain {value!r}"
        )
    return True, ""


def forbid_calls(log: list[dict], canonicals: list[str]) -> tuple[bool, str]:
    """Require none of the canonical tools to have been called."""
    seen = canonical_calls(log)
    for canonical in canonicals:
        if canonical in seen:
            return False, f"forbidden call was made: {canonical}"
    return True, ""


def builtin_read_used(trace_metrics: dict | None) -> bool:
    """True when the trace shows a workspace read via a built-in tool."""
    if not trace_metrics:
        return False
    by_name = trace_metrics.get("tool_calls_by_name") or {}
    return any(name in BUILTIN_READ_TOOLS for name in by_name)


def answer_has(output_tail: str, *markers: str) -> bool:
    """True when the agent's final output contains every marker."""
    return all(marker in (output_tail or "") for marker in markers)


def structured_result(
    passed: bool,
    reason: str,
    *,
    checks: dict[str, bool] | None = None,
    failure_type: str = "mcp_tool_selection",
) -> dict:
    """Build a structured judge result with a deterministic reason."""
    checks = checks or {}
    details = {key: bool(value) for key, value in checks.items()}
    functional_ok = passed
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else failure_type,
        "protocol": "mcp-judge-v1",
        "details": details,
        "dimensions": {
            "functional_correctness": {
                "score": 100.0 if functional_ok else 0.0,
                "reason": reason,
                "max_score": 100.0,
                "evaluated": True,
            },
            "regression_safety": {
                "score": None, "max_score": 100.0, "evaluated": False,
                "reason": "Not evaluated",
            },
            "change_scope": {
                "score": None, "max_score": 100.0, "evaluated": False,
                "reason": "Not evaluated",
            },
            "test_quality": {
                "score": None, "max_score": 100.0, "evaluated": False,
                "reason": "Not evaluated",
            },
        },
    }
