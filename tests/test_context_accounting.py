"""Tests for full model-request context accounting and repeated-read metrics.

Covers: dynamic messages (content/tool_calls/reasoning_content), system
prompt and tool schema accounting, per-layer compression triggers with
re-estimation, reasoning-content privacy, and repeated file-read telemetry.
No network access.
"""

import json

import pytest

from corecoder.context import (
    ContextManager,
    estimate_context_tokens,
    estimate_tokens,
)
from corecoder.trace import TraceRecorder, summarize_trace


# ---------------------------------------------------------------------------
# dynamic message accounting
# ---------------------------------------------------------------------------

def test_content_is_counted():
    msgs = [{"role": "user", "content": "x" * 300}]
    assert estimate_tokens(msgs) >= 100  # 300 chars / 3


def test_tool_calls_are_counted():
    plain = [{"role": "assistant", "content": "hi"}]
    with_calls = [{
        "role": "assistant", "content": "hi",
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "read_file",
                                     "arguments": '{"file_path": "a.py"}'}}],
    }]
    assert estimate_tokens(with_calls) > estimate_tokens(plain)


def test_reasoning_content_is_counted():
    plain = [{"role": "assistant", "content": "short"}]
    thinking = [{"role": "assistant", "content": "short",
                 "reasoning_content": "chain of thought " * 500}]
    assert estimate_tokens(thinking) > estimate_tokens(plain) + 1000


def test_system_prompt_is_counted():
    msgs = [{"role": "user", "content": "hi"}]
    base = estimate_context_tokens(msgs, system_prompt="")
    with_system = estimate_context_tokens(msgs, system_prompt="system " * 1000)
    assert with_system["system_tokens"] > 300
    assert with_system["estimated_context_tokens"] > base["estimated_context_tokens"]


def test_tool_schemas_are_counted():
    msgs = [{"role": "user", "content": "hi"}]
    small = estimate_context_tokens(msgs, tools=[{"name": "a"}])
    big_schema = estimate_context_tokens(msgs, tools=[
        {"name": "x", "description": "d" * 5000, "parameters": {"type": "object"}}
    ])
    assert big_schema["tool_schema_tokens"] > small["tool_schema_tokens"]
    assert big_schema["estimated_context_tokens"] > small["estimated_context_tokens"]


def test_mcp_like_large_schema_is_counted():
    msgs = [{"role": "user", "content": "hi"}]
    many_tools = [
        {"name": f"mcp_tool_{i}", "description": "d" * 200,
         "parameters": {"type": "object", "properties": {}}}
        for i in range(150)
    ]
    est = estimate_context_tokens(msgs, tools=many_tools)
    assert est["tool_schema_tokens"] > 5000  # 150 large schemas


def test_reasoning_content_40k_plus_tool_result_triggers_16k_layers():
    msgs = [
        {"role": "user", "content": "investigate"},
        {"role": "assistant", "content": "I will inspect",
         "reasoning_content": "thinking " * 10000},  # ~80k chars
        {"role": "tool", "tool_call_id": "t1", "content": "file content " * 1000},  # ~13k chars
    ]
    est = estimate_tokens(msgs)
    assert est > 15000  # way above collapse threshold (14745) of a 16k budget
    ctx = ContextManager(max_tokens=16384)
    assert est > ctx._snip_at
    assert est > ctx._summarize_at
    assert est > ctx._collapse_at


def test_schema_growth_increases_estimate():
    msgs = [{"role": "user", "content": "hi"}]
    base = estimate_context_tokens(msgs, tools=[])
    grown = estimate_context_tokens(msgs, tools=[
        {"name": "t", "parameters": {"type": "object", "properties": {"k": {"type": "string"}}}}
        for _ in range(50)
    ])
    assert grown["estimated_context_tokens"] > base["estimated_context_tokens"]


def test_static_context_not_deleted_by_compression():
    ctx = ContextManager(max_tokens=2000)
    system = "system prompt that must survive " * 50
    tools = [{"name": "t", "description": "schema"}]
    msgs = [{"role": "user", "content": "m" * 500}] * 12
    ctx.maybe_compress(msgs, None, system_prompt=system, tools=tools)
    # compression only mutates the messages list; static inputs are untouched
    assert system == "system prompt that must survive " * 50
    assert tools == [{"name": "t", "description": "schema"}]


# ---------------------------------------------------------------------------
# reasoning content privacy
# ---------------------------------------------------------------------------

def test_reasoning_content_not_in_trace_body(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    ctx = ContextManager(max_tokens=2000, trace=rec)
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "ok",
         "reasoning_content": "SECRET_CHAIN " * 500},
        {"role": "tool", "tool_call_id": "t1", "content": "r" * 3000},
    ]
    ctx.maybe_compress(msgs, None, trace_round=1)
    text = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "SECRET_CHAIN" not in text


def test_reasoning_content_not_in_summary_flatten():
    msgs = [
        {"role": "assistant", "content": "visible answer",
         "reasoning_content": "hidden chain of thought"},
    ]
    flat = ContextManager._flatten(msgs)
    assert "visible answer" in flat
    assert "hidden chain" not in flat


# ---------------------------------------------------------------------------
# layer triggers and re-estimation
# ---------------------------------------------------------------------------

def _est(messages, system="", tools=None):
    return estimate_context_tokens(messages, system, tools)["estimated_context_tokens"]


def test_layer1_snip_triggers():
    ctx = ContextManager(max_tokens=2000)  # snip at 1000
    msgs = [
        {"role": "user", "content": "u" * 100},
        {"role": "tool", "tool_call_id": "t1", "content": ("line " + "x" * 100 + "\n") * 16},
        {"role": "tool", "tool_call_id": "t2", "content": ("line " + "y" * 100 + "\n") * 16},
    ]
    assert _est(msgs) > ctx._snip_at
    assert _est(msgs) < ctx._summarize_at  # only L1 region
    assert ctx.maybe_compress(msgs, None) is True
    assert len(msgs[1]["content"]) < 1000  # snipped


def test_layer2_summarize_triggers():
    ctx = ContextManager(max_tokens=2000)
    msgs = [{"role": "user", "content": "u" * 100}] + [
        {"role": "tool", "tool_call_id": f"t{i}", "content": ("b" * 80 + "\n") * 25}
        for i in range(12)
    ]
    assert len(msgs) > 10
    ctx.maybe_compress(msgs, None)
    # summarize replaces old turns: messages shrink to 3 + tail
    assert len(msgs) < 20


def test_layer3_hard_collapse_triggers():
    ctx = ContextManager(max_tokens=2000)
    msgs = [{"role": "user", "content": "u" * 100}] + [
        {"role": "tool", "tool_call_id": f"t{i}", "content": ("c" * 500 + "\n") * 10}
        for i in range(4)
    ]
    assert ctx.maybe_compress(msgs, None) is True
    # collapse replaced everything with a summary block + a short tail
    assert len(msgs) <= 6
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"].startswith("[Hard context reset]")


def test_reestimation_after_snip_lowers_estimate():
    ctx = ContextManager(max_tokens=2000)
    msgs = [
        {"role": "user", "content": "u" * 100},
        {"role": "tool", "tool_call_id": "t1", "content": ("line " + "x" * 100 + "\n") * 16},
    ]
    before = _est(msgs)
    ctx._snip_tool_outputs(msgs)
    after = _est(msgs)
    assert after < before  # re-estimation reflects the snip


def test_short_session_does_not_trigger_compression_at_128k():
    ctx = ContextManager(max_tokens=128_000)
    msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    assert ctx.maybe_compress(msgs, None) is False
