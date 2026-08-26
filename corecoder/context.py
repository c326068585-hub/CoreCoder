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
from typing import TYPE_CHECKING, Any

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
        memory: Any | None = None,
    ) -> bool:
        """Apply compression layers as needed. Returns True if any happened.

        Thresholds are judged on the full estimated context
        (messages + system prompt + active tool schemas), re-estimated after
        every layer so the next layer only fires when the estimate is still
        above its threshold. When ``memory`` (StructuredTaskMemory) is given,
        L2/L3 use the same summary call to also extract a structured memory
        patch — no extra LLM call.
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
            if self._summarize_old(messages, llm, keep_recent=8, memory=memory,
                                   trace_round=trace_round):
                compressed = True
                est = estimate_context_tokens(messages, system_prompt, tools)
                current = est["estimated_context_tokens"]
                self._emit_compress("summarize", before, current, trace_round, est)

        # Layer 3: hard collapse - last resort
        if current > self._collapse_at and len(messages) > 4:
            before = current
            self._hard_collapse(messages, llm, memory=memory, trace_round=trace_round)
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

    @staticmethod
    def _complete_suffix(messages: list[dict], max_messages: int
                         ) -> tuple[list[dict], list[dict]]:
        """Split ``messages`` into ``(before, keep)`` without splitting
        assistant(tool_calls)+tool-result groups.

        ``keep`` is the last up-to ``max_messages`` messages, expanded
        backward so it never STARTS with a tool result whose assistant
        tool-call message was cut. A suffix that starts at an assistant
        tool-call message automatically includes every following tool
        result (they are contiguous), so groups stay atomic: a retained
        tool result always has its assistant turn present, and a retained
        assistant tool-call turn always keeps its reasoning_content and
        tool results.
        """
        if max_messages < 1:
            max_messages = 1
        keep = messages[-max_messages:]
        start = len(messages) - len(keep)
        while keep and keep[0].get("role") == "tool" and start > 0:
            start -= 1
            keep = messages[start:]
        return messages[:start], keep

    def _summarize_old(self, messages: list[dict], llm: LLM | None,
                       keep_recent: int = 8, memory: Any | None = None,
                       trace_round: int | None = None) -> bool:
        """Layer 2: Summarize old conversation, keep recent messages intact.

        The retained tail never splits a tool-call group, and no synthetic
        assistant turn is injected (a fabricated assistant message without
        reasoning_content breaks thinking-mode providers' replay contract).
        """
        if len(messages) <= keep_recent:
            return False

        old, tail = self._complete_suffix(messages, keep_recent)

        summary, patch = self._get_summary(old, llm, memory, trace_round)

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"[Context compressed - conversation summary]\n{summary}",
        })
        messages.extend(tail)
        if memory is not None and patch is not None:
            memory.apply_patch(patch)
        return True

    def _hard_collapse(self, messages: list[dict], llm: LLM | None,
                       memory: Any | None = None,
                       trace_round: int | None = None):
        """Layer 3: Emergency compression. Keep a bounded, structurally
        complete tail (atomic tool-call groups) + summary.

        No synthetic assistant message is inserted: after the reset the
        conversation is ``[user summary, ...complete groups]``, which is a
        legal replay for OpenAI-style and thinking-mode providers.
        """
        max_keep = 4 if len(messages) > 4 else 2
        old, tail = self._complete_suffix(messages, max_keep)
        summary, patch = self._get_summary(old, llm, memory, trace_round)

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"[Hard context reset]\n{summary}",
        })
        messages.extend(tail)
        if memory is not None and patch is not None:
            memory.apply_patch(patch)

    def _get_summary(self, messages: list[dict], llm: LLM | None,
                     memory: Any | None = None,
                     trace_round: int | None = None) -> tuple[str, dict | None]:
        """Generate summary via LLM or fallback to extraction.

        Returns (summary_text, memory_patch_or_None). When memory is enabled,
        the SAME LLM call is asked to return JSON {summary, memory} and the
        patch is applied by the caller. On parse failure the full model output
        is used as the plain summary and memory stays untouched (the failure
        is counted).
        """
        flat = self._flatten(messages)
        summary_prompt = (
            "Compress this conversation into a brief summary. "
            "Preserve: file paths edited, key decisions made, "
            "errors encountered, current task state. "
            "Drop: verbose command output, code listings, "
            "redundant back-and-forth."
        )
        if memory is not None:
            # Same single call: plain summary + structured memory extraction.
            summary_prompt += (
                "\n\nAlso extract structured task memory. Respond with JSON "
                "exactly like: "
                '{"summary": "<plain summary>", "memory": '
                '{"completed_steps": [...], "pending_steps": [...], '
                '"decisions": [...], "unresolved_errors": [...], '
                '"test_status": "...", "next_action": "..."}}'
            )

        if llm:
            try:
                resp = llm.chat(
                    messages=[
                        {"role": "system", "content": summary_prompt},
                        {"role": "user", "content": flat[:15000]},
                    ],
                    purpose="context_summary",
                )
                output = resp.content
                if memory is not None:
                    from .memory import parse_structured_summary
                    summary, patch = parse_structured_summary(output)
                    if patch is None:
                        memory.record_extract_failure()
                        if self.trace is not None:
                            self.trace.record(
                                "memory_extract_failure",
                                round=trace_round or 0,
                                metadata={"count": memory.extract_failures},
                            )
                    return summary or output, patch
                return output, None
            except Exception:
                pass

        # fallback: extract key lines (no memory patch without an LLM)
        return self._extract_key_info(messages), None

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
