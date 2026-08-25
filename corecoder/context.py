"""Multi-layer context compression.

Claude Code uses a 4-layer strategy:
  1. HISTORY_SNIP   - trim old tool outputs to a one-line summary
  2. Microcompact   - LLM-powered summary of old turns (cached)
  3. CONTEXT_COLLAPSE - aggressive compression when nearing hard limit
  4. Autocompact    - periodic background compaction

CoreCoder implements the same idea in 3 layers:
  Layer 1 (tool_snip)   - replace verbose tool results with truncated versions
  Layer 2 (summarize)   - LLM-powered summary of old conversation
  Layer 3 (hard_collapse) - last resort: drop everything except summary + recent
"""

from __future__ import annotations
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLM
    from .trace import TraceRecorder


def _approx_tokens(text: str) -> int:
    """Rough token count. ~3.5 chars/token for mixed en/zh content."""
    return len(text) // 3


def _serialize_for_estimate(value) -> str:
    """Stable serialization for token estimation (no uncontrolled str())."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _message_tokens(messages: list[dict]) -> int:
    """Count every field of every message: role, content, tool_call_id,
    name, tool_calls and reasoning_content — the full dynamic payload."""
    total = 0
    for message in messages:
        if not isinstance(message, dict):
            total += _approx_tokens(_serialize_for_estimate(message))
            continue
        for key, value in message.items():
            if value is None:
                continue
            total += _approx_tokens(_serialize_for_estimate(value))
    return total


def estimate_tokens(messages: list[dict]) -> int:
    """Estimate tokens for the dynamic messages of a request.

    Covers the full message payload (including assistant reasoning_content),
    so the estimate tracks what is actually sent to the model.
    """
    return _message_tokens(messages)


def estimate_context_tokens(
    messages: list[dict],
    system_prompt: str = "",
    tools: list[dict] | None = None,
) -> dict:
    """Estimate the full next-request context.

    dynamic messages + system prompt + active tool schemas =
    estimated_context_tokens. Tool schemas are passed per call so
    MCP/progressive-disclosure schema changes are always accounted.
    """
    message_tokens = _message_tokens(messages)
    system_tokens = _approx_tokens(system_prompt) if system_prompt else 0
    tool_schema_tokens = (
        _approx_tokens(_serialize_for_estimate(tools)) if tools else 0
    )
    return {
        "message_tokens": message_tokens,
        "system_tokens": system_tokens,
        "tool_schema_tokens": tool_schema_tokens,
        "estimated_context_tokens": (
            message_tokens + system_tokens + tool_schema_tokens
        ),
    }


class ContextManager:
    def __init__(self, max_tokens: int = 128_000, trace: TraceRecorder | None = None):
        self.max_tokens = max_tokens
        # Optional TraceRecorder; compression events are recorded when set.
        self.trace = trace
        # layer thresholds (fraction of max_tokens)
        self._snip_at = int(max_tokens * 0.50)    # 50% -> snip tool outputs
        self._summarize_at = int(max_tokens * 0.70)  # 70% -> LLM summarize
        self._collapse_at = int(max_tokens * 0.90)   # 90% -> hard collapse

    def maybe_compress(
        self,
        messages: list[dict],
        llm: LLM | None = None,
        trace_round: int | None = None,
        system_prompt: str = "",
        tools: list[dict] | None = None,
    ) -> bool:
        """Apply compression layers as needed. Returns True if any happened.

        Thresholds are judged on the full estimated context
        (messages + system prompt + active tool schemas), re-estimated after
        every layer so the next layer only fires when the estimate is still
        above its threshold.
        """
        est = estimate_context_tokens(messages, system_prompt, tools)
        current = est["estimated_context_tokens"]
        compressed = False

        # Layer 1: snip verbose tool outputs
        if current > self._snip_at:
            before = current
            if self._snip_tool_outputs(messages):
                compressed = True
                est = estimate_context_tokens(messages, system_prompt, tools)
                current = est["estimated_context_tokens"]
                self._emit_compress("tool_snip", before, current, trace_round, est)

        # Layer 2: LLM-powered summarization of old turns
        if current > self._summarize_at and len(messages) > 10:
            before = current
            if self._summarize_old(messages, llm, keep_recent=8):
                compressed = True
                est = estimate_context_tokens(messages, system_prompt, tools)
                current = est["estimated_context_tokens"]
                self._emit_compress("summarize", before, current, trace_round, est)

        # Layer 3: hard collapse - last resort
        if current > self._collapse_at and len(messages) > 4:
            before = current
            self._hard_collapse(messages, llm)
            compressed = True
            est = estimate_context_tokens(messages, system_prompt, tools)
            current = est["estimated_context_tokens"]
            self._emit_compress("hard_collapse", before, current, trace_round, est)

        return compressed

    def _emit_compress(
        self,
        layer: str,
        before_tokens: int,
        after_tokens: int,
        trace_round: int | None,
        estimate: dict | None = None,
    ) -> None:
        """Record a numeric-only context_compress event. Never any content:
        no system prompt text, no tool schema text, no reasoning_content."""
        if self.trace is not None:
            metadata = {
                "layer": layer,
                "max_context_tokens": self.max_tokens,
                "estimated_tokens_before": before_tokens,
                "estimated_tokens_after": after_tokens,
            }
            if estimate is not None:
                metadata["message_tokens"] = estimate["message_tokens"]
                metadata["system_tokens"] = estimate["system_tokens"]
                metadata["tool_schema_tokens"] = estimate["tool_schema_tokens"]
            self.trace.record(
                "context_compress",
                round=trace_round or 0,
                metadata=metadata,
            )

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        """Layer 1: Truncate tool results over 1500 chars to their first/last lines.

        This mirrors Claude Code's HISTORY_SNIP which replaces old tool outputs
        with a one-line summary to reclaim context space.
        """
        changed = False
        for m in messages:
            if m.get("role") != "tool":
                continue
            content = m.get("content", "")
            if len(content) <= 1500:
                continue
            lines = content.splitlines()
            if len(lines) <= 6:
                continue
            # keep first 3 + last 3 lines
            snipped = (
                "\n".join(lines[:3])
                + f"\n... ({len(lines)} lines, snipped to save context) ...\n"
                + "\n".join(lines[-3:])
            )
            m["content"] = snipped
            changed = True
        return changed

    def _summarize_old(self, messages: list[dict], llm: LLM | None,
                       keep_recent: int = 8) -> bool:
        """Layer 2: Summarize old conversation, keep recent messages intact."""
        if len(messages) <= keep_recent:
            return False

        old = messages[:-keep_recent]
        tail = messages[-keep_recent:]

        summary = self._get_summary(old, llm)

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"[Context compressed - conversation summary]\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": "Got it, I have the context from our earlier conversation.",
        })
        messages.extend(tail)
        return True

    def _hard_collapse(self, messages: list[dict], llm: LLM | None):
        """Layer 3: Emergency compression. Keep only last 4 messages + summary."""
        tail = messages[-4:] if len(messages) > 4 else messages[-2:]
        summary = self._get_summary(messages[:-len(tail)], llm)

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"[Hard context reset]\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": "Context restored. Continuing from where we left off.",
        })
        messages.extend(tail)

    def _get_summary(self, messages: list[dict], llm: LLM | None) -> str:
        """Generate summary via LLM or fallback to extraction."""
        flat = self._flatten(messages)

        if llm:
            try:
                resp = llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Compress this conversation into a brief summary. "
                                "Preserve: file paths edited, key decisions made, "
                                "errors encountered, current task state. "
                                "Drop: verbose command output, code listings, "
                                "redundant back-and-forth."
                            ),
                        },
                        {"role": "user", "content": flat[:15000]},
                    ],
                    purpose="context_summary",
                )
                return resp.content
            except Exception:
                pass

        # fallback: extract key lines
        return self._extract_key_info(messages)

    @staticmethod
    def _flatten(messages: list[dict]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "?")
            text = m.get("content", "") or ""
            if text:
                parts.append(f"[{role}] {text[:400]}")
        return "\n".join(parts)

    @staticmethod
    def _extract_key_info(messages: list[dict]) -> str:
        """Fallback: extract file paths, errors, and decisions without LLM."""
        import re
        files_seen = set()
        errors = []
        decisions = []

        for m in messages:
            text = m.get("content", "") or ""
            # extract file paths
            for match in re.finditer(r'[\w./\-]+\.\w{1,5}', text):
                files_seen.add(match.group())
            # extract error lines
            for line in text.splitlines():
                if 'error' in line.lower() or 'Error' in line:
                    errors.append(line.strip()[:150])

        parts = []
        if files_seen:
            parts.append(f"Files touched: {', '.join(sorted(files_seen)[:20])}")
        if errors:
            parts.append(f"Errors seen: {'; '.join(errors[:5])}")
        return "\n".join(parts) or "(no extractable context)"
