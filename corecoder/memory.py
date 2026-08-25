"""Structured Task Memory - pinned working state for long agent tasks.

Phase 2B. Architecture:

    Conversation -> L2 compression -> Summary + Memory Patch
        -> StructuredTaskMemory -> Pinned System Context -> next round

Design rules:

- Memory is Agent-local state; sub-agents get their own (no parent merge).
- ``objective`` is immutable and initialized from the user task.
- ``files_read`` / ``files_modified`` are maintained deterministically from
  the tool lifecycle (never by the model).
- The remaining semantic fields (completed/pending/decisions/errors/
  test_status/next_action) are patched by the single existing L2
  context_summary LLM call (no extra LLM call).
- Everything is size-bounded so the pinned section stays well under
  ~768 estimated tokens even at an 8k context budget.
- Memory content never enters traces: only numeric telemetry.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

# ---------------------------------------------------------------------------
# bounds
# ---------------------------------------------------------------------------

MAX_RENDERED_EST_TOKENS = 768
MAX_COMPLETED = 8
MAX_PENDING = 8
MAX_DECISIONS = 8
MAX_ERRORS = 5
MAX_FILES = 24
MAX_ITEM_CHARS = 200

# Priority when pruning over-long lists: pending/next action are most
# important, then recent decisions/errors, then completed history, then files.
_PRUNING_PRIORITY = ("pending_steps", "next_action", "decisions",
                     "unresolved_errors", "completed_steps", "files_modified",
                     "files_read")


def _approx_tokens(text: str) -> int:
    """Same cheap estimator as ContextManager (chars / 3)."""
    return len(text) // 3


def _normalize_path(path: str) -> str:
    """Normalize a file path for memory (internal, repository-relative-ish).

    Handles "./foo.py" vs "foo.py" vs "a/../foo.py". Never resolves to a
    machine absolute path.
    """
    return os.path.normpath(path.replace("\\", "/"))


def _bounded_list(items: list[str], limit: int) -> list[str]:
    return [str(item)[:MAX_ITEM_CHARS] for item in items[:limit]]


# ---------------------------------------------------------------------------
# structured summary parsing
# ---------------------------------------------------------------------------

def _extract_json_object(text: str) -> dict | None:
    """Extract a JSON object from raw / fenced / loosely-wrapped text."""
    if not text:
        return None
    stripped = text.strip()
    # strip leading/trailing prose: find the outermost { ... }
    start = stripped.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = stripped[start : i + 1]
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    return None
                if isinstance(parsed, dict):
                    return parsed
                return None
    return None


def parse_structured_summary(output: str) -> tuple[str | None, dict | None]:
    """Parse an L2 summary response into (summary_text, memory_patch).

    Accepts raw JSON, fenced JSON, or prose containing a JSON object.
    Returns (None, None) when no valid JSON object is found.
    """
    obj = _extract_json_object(output)
    if obj is None:
        return None, None
    summary = obj.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = None
    memory = obj.get("memory")
    if not isinstance(memory, dict) or not memory:
        memory = None
    return summary, memory


# ---------------------------------------------------------------------------
# structured task memory
# ---------------------------------------------------------------------------

class StructuredTaskMemory:
    """Pinned structured working state for one Agent."""

    def __init__(self, objective: str = ""):
        self.objective = objective[:MAX_ITEM_CHARS]
        self.completed_steps: list[str] = []
        self.pending_steps: list[str] = []
        self.decisions: list[str] = []
        self.unresolved_errors: list[str] = []
        self.test_status: str | None = None
        self.next_action: str | None = None
        self.files_read: set[str] = set()
        self.files_modified: set[str] = set()
        self.revision: int = 0
        self.extract_failures: int = 0
        self.peak_estimated_tokens: int = 0

    # ------------------------------------------------------------------
    # deterministic tool-derived updates
    # ------------------------------------------------------------------

    def record_read(self, path: str) -> bool:
        normalized = _normalize_path(path)
        if normalized in self.files_read:
            return False
        self.files_read.add(normalized)
        self.revision += 1
        return True

    def record_modified(self, path: str) -> bool:
        normalized = _normalize_path(path)
        if normalized in self.files_modified:
            return False
        self.files_modified.add(normalized)
        self.revision += 1
        return True

    # ------------------------------------------------------------------
    # structured extraction patch (from the single L2 summary call)
    # ------------------------------------------------------------------

    def apply_patch(self, patch: dict) -> set[str]:
        """Apply a memory patch; returns the set of changed field names."""
        changed: set[str] = set()

        def _set_list(name: str, key: str, limit: int, replace: bool) -> None:
            value = patch.get(key)
            if not isinstance(value, list) or not value:
                return
            items = _bounded_list(value, limit)
            current = getattr(self, name)
            if replace:
                if items != current:
                    setattr(self, name, items)
                    changed.add(name)
            else:  # merge + dedup, keep order
                merged = list(dict.fromkeys([*current, *items]))[:limit]
                if merged != current:
                    setattr(self, name, merged)
                    changed.add(name)

        # pending: model regenerates the remaining task list -> replace
        _set_list("pending_steps", "pending_steps", MAX_PENDING, replace=True)
        # completed: merge + dedup
        _set_list("completed_steps", "completed_steps", MAX_COMPLETED, replace=False)
        # decisions: merge + dedup
        _set_list("decisions", "decisions", MAX_DECISIONS, replace=False)
        # unresolved_errors: refresh current errors -> replace
        _set_list("unresolved_errors", "unresolved_errors", MAX_ERRORS, replace=True)

        test_status = patch.get("test_status")
        if isinstance(test_status, str) and test_status.strip():
            if self.test_status != test_status.strip()[:MAX_ITEM_CHARS]:
                self.test_status = test_status.strip()[:MAX_ITEM_CHARS]
                changed.add("test_status")

        next_action = patch.get("next_action")
        if isinstance(next_action, str) and next_action.strip():
            if self.next_action != next_action.strip()[:MAX_ITEM_CHARS]:
                self.next_action = next_action.strip()[:MAX_ITEM_CHARS]
                changed.add("next_action")

        # objective is immutable; files_* are never patched by the model
        if changed:
            self.revision += 1
        self._enforce_bounds()
        return changed

    def record_extract_failure(self) -> None:
        self.extract_failures += 1

    # ------------------------------------------------------------------
    # bounds
    # ------------------------------------------------------------------

    def _enforce_bounds(self) -> None:
        self.completed_steps = self.completed_steps[:MAX_COMPLETED]
        self.pending_steps = self.pending_steps[:MAX_PENDING]
        self.decisions = self.decisions[:MAX_DECISIONS]
        self.unresolved_errors = self.unresolved_errors[:MAX_ERRORS]
        self.files_read = set(sorted(self.files_read)[:MAX_FILES])
        self.files_modified = set(sorted(self.files_modified)[:MAX_FILES])
        # global token bound: prune lowest-priority fields first
        while self.render() and _approx_tokens(self.render()) > MAX_RENDERED_EST_TOKENS:
            pruned = False
            for name in _PRUNING_PRIORITY:
                if name in ("pending_steps", "decisions", "unresolved_errors",
                            "completed_steps"):
                    attr = getattr(self, name)
                    if attr:
                        setattr(self, name, attr[:-1])
                        pruned = True
                        break
                elif name == "next_action":
                    if self.next_action:
                        self.next_action = None
                        pruned = True
                        break
                elif name in ("files_modified", "files_read"):
                    attr = getattr(self, name)
                    if attr:
                        removed = sorted(attr)[-1]
                        attr.discard(removed)
                        pruned = True
                        break
            if not pruned:
                break
        self.peak_estimated_tokens = max(self.peak_estimated_tokens, self.estimated_tokens())

    def estimated_tokens(self) -> int:
        return _approx_tokens(self.render())

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Render the pinned system section (empty when there is no state)."""
        lines: list[str] = []
        if self.objective:
            lines.append(f"Objective: {self.objective}")
        if self.completed_steps:
            lines.append("Completed:")
            for step in self.completed_steps:
                lines.append(f"- {step}")
        if self.pending_steps:
            lines.append("Pending:")
            for step in self.pending_steps:
                lines.append(f"- {step}")
        if self.decisions:
            lines.append("Decisions:")
            for decision in self.decisions:
                lines.append(f"- {decision}")
        if self.files_read:
            lines.append("Files read: " + ", ".join(sorted(self.files_read)))
        if self.files_modified:
            lines.append("Files modified: " + ", ".join(sorted(self.files_modified)))
        if self.unresolved_errors:
            lines.append("Unresolved errors:")
            for error in self.unresolved_errors:
                lines.append(f"- {error}")
        if self.test_status:
            lines.append(f"Test status: {self.test_status}")
        if self.next_action:
            lines.append(f"Next action: {self.next_action}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # trace telemetry (numbers only, never content)
    # ------------------------------------------------------------------

    def trace_metadata(self) -> dict:
        return {
            "revision": self.revision,
            "memory_estimated_tokens": self.estimated_tokens(),
            "completed_count": len(self.completed_steps),
            "pending_count": len(self.pending_steps),
            "decision_count": len(self.decisions),
            "error_count": len(self.unresolved_errors),
            "files_read_count": len(self.files_read),
            "files_modified_count": len(self.files_modified),
        }


__all__ = [
    "MAX_RENDERED_EST_TOKENS",
    "StructuredTaskMemory",
    "parse_structured_summary",
]
