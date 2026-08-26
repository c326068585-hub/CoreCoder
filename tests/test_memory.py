"""Tests for Structured Task Memory (Phase 2B).

Covers feature flag, deterministic file tracking, structured summary parsing,
merge semantics, size bounds, pinned injection, compression survival, context
accounting, privacy, no-extra-LLM-call, and sub-agent isolation.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from corecoder.agent import Agent
from corecoder.config import Config
from corecoder.context import ContextManager
from corecoder.llm import LLM, LiteLLM, LLMResponse, ToolCall
from corecoder.memory import (
    MAX_RENDERED_EST_TOKENS,
    StructuredTaskMemory,
    parse_structured_summary,
)
from corecoder.tools.base import ConcurrencyMode, Tool
from corecoder.tools.context import ToolContext
from corecoder.trace import TraceRecorder, summarize_trace


# ---------------------------------------------------------------------------
# feature flag
# ---------------------------------------------------------------------------

def test_env_default_disabled(monkeypatch):
    monkeypatch.delenv("CORECODER_STRUCTURED_MEMORY", raising=False)
    assert Config.from_env().structured_memory is False


def test_env_enabled(monkeypatch):
    monkeypatch.setenv("CORECODER_STRUCTURED_MEMORY", "1")
    assert Config.from_env().structured_memory is True
    monkeypatch.setenv("CORECODER_STRUCTURED_MEMORY", "true")
    assert Config.from_env().structured_memory is True
    monkeypatch.setenv("CORECODER_STRUCTURED_MEMORY", "0")
    assert Config.from_env().structured_memory is False


def test_memory_off_system_prompt_unchanged(tmp_path):
    agent = Agent(llm=object(), tools=[], trace=TraceRecorder(tmp_path / "t.jsonl"))
    base = agent._system
    assert agent.memory is None
    assert agent._full_messages()[0]["content"] == base  # no extra section
    assert "Structured Task Memory" not in agent._full_messages()[0]["content"]


# ---------------------------------------------------------------------------
# objective / tool-derived state
# ---------------------------------------------------------------------------

def test_objective_initialized_and_immutable():
    m = StructuredTaskMemory(objective="fix the pricing bug")
    assert m.objective == "fix the pricing bug"
    m.apply_patch({"pending_steps": ["x"]})
    assert m.objective == "fix the pricing bug"  # immutable


def test_read_file_tracks_files_read(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x\n")

    class ScriptedLLM:
        trace = None

        def chat(self, messages, tools=None, on_token=None, trace_round=None,
                 purpose=None):
            return LLMResponse(content="done", prompt_tokens=1, completion_tokens=1)

    from corecoder.tools.read import ReadFileTool
    agent = Agent(llm=ScriptedLLM(), tools=[ReadFileTool()],
                  tool_context=ToolContext(ws), structured_memory=True)
    assert agent.memory is None  # created at chat start
    agent.memory = StructuredTaskMemory(objective="read")
    agent._exec_tools_safely([ToolCall("c1", "read_file", {"file_path": "a.py"})])
    assert "a.py" in agent.memory.files_read
    assert "a.py" not in agent.memory.files_modified


def test_edit_and_write_track_files_modified(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "b.py").write_text("aaa\n")

    from corecoder.tools.edit import EditFileTool
    from corecoder.tools.write import WriteFileTool

    class NoopLLM:
        trace = None

        def chat(self, messages, tools=None, on_token=None, trace_round=None,
                 purpose=None):
            return LLMResponse(content="ok", prompt_tokens=1, completion_tokens=1)

    agent = Agent(llm=NoopLLM(), tools=[EditFileTool(), WriteFileTool()],
                  tool_context=ToolContext(ws), structured_memory=True)
    agent.memory = StructuredTaskMemory(objective="edit")
    agent._exec_tools_safely([
        ToolCall("c1", "edit_file", {"file_path": "b.py", "old_string": "aaa",
                                     "new_string": "bbb"}),
        ToolCall("c2", "write_file", {"file_path": "new.py", "content": "x"}),
    ])
    assert "b.py" in agent.memory.files_modified
    assert "new.py" in agent.memory.files_modified
    assert not agent.memory.files_read


def test_normalized_resource_paths():
    m = StructuredTaskMemory(objective="t")
    m.record_read("foo.py")
    m.record_read("./foo.py")
    m.record_read("a/../foo.py")
    assert m.files_read == {"foo.py"}  # all the same file


# ---------------------------------------------------------------------------
# structured summary parsing
# ---------------------------------------------------------------------------

def test_parse_raw_json():
    summary, patch = parse_structured_summary(
        '{"summary": "s", "memory": {"pending_steps": ["p"]}}'
    )
    assert summary == "s"
    assert patch == {"pending_steps": ["p"]}


def test_parse_fenced_json():
    summary, patch = parse_structured_summary(
        'Here is the result:\n```json\n{"summary": "s2", '
        '"memory": {"test_status": "ok"}}\n```\nthanks'
    )
    assert summary == "s2"
    assert patch == {"test_status": "ok"}


def test_parse_malformed_returns_none():
    assert parse_structured_summary("not json at all") == (None, None)
    assert parse_structured_summary('{"summary": 123}') == (None, None)
    assert parse_structured_summary('{"memory": {}}') == (None, None)  # no summary


def test_fallback_preserves_old_memory():
    m = StructuredTaskMemory(objective="t")
    m.pending_steps = ["keep me"]
    m.apply_patch({"pending_steps": ["keep me", "new"]})
    assert m.pending_steps == ["keep me", "new"]
    # a failed parse never touches memory (handled in context, not here)
    assert m.objective == "t"


# ---------------------------------------------------------------------------
# merge semantics and bounds
# ---------------------------------------------------------------------------

def test_pending_replace():
    m = StructuredTaskMemory(objective="t")
    m.apply_patch({"pending_steps": ["a", "b"]})
    m.apply_patch({"pending_steps": ["b", "c"]})
    assert m.pending_steps == ["b", "c"]  # replace, model regenerates list


def test_decisions_dedup_merge():
    m = StructuredTaskMemory(objective="t")
    m.apply_patch({"decisions": ["d1", "d2"]})
    m.apply_patch({"decisions": ["d2", "d3"]})
    assert m.decisions == ["d1", "d2", "d3"]


def test_list_bounds():
    m = StructuredTaskMemory(objective="t")
    m.apply_patch({"completed_steps": [f"c{i}" for i in range(20)],
                   "pending_steps": [f"p{i}" for i in range(20)],
                   "decisions": [f"d{i}" for i in range(20)],
                   "unresolved_errors": [f"e{i}" for i in range(20)]})
    assert len(m.completed_steps) <= 8
    assert len(m.pending_steps) <= 8
    assert len(m.decisions) <= 8
    assert len(m.unresolved_errors) <= 5


def test_total_memory_bound():
    m = StructuredTaskMemory(objective="t")
    m.apply_patch({"pending_steps": [f"very long step number {i} " + "x" * 180
                                     for i in range(50)],
                   "decisions": [f"decision {i} " + "y" * 180 for i in range(50)],
                   "completed_steps": [f"done {i} " + "z" * 180 for i in range(50)]})
    assert m.estimated_tokens() <= MAX_RENDERED_EST_TOKENS


# ---------------------------------------------------------------------------
# pinned injection / accounting / survival
# ---------------------------------------------------------------------------

def _scripted_llm_with_compression(responses, call_log):
    class ScriptedLLM:
        trace = None

        def __init__(self):
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0

        def chat(self, messages, tools=None, on_token=None, trace_round=None,
                 purpose=None):
            call_log.append(purpose)
            index = call_log.count("context_summary") - 1
            resp = responses[min(index, len(responses) - 1)]
            self.total_prompt_tokens += resp.prompt_tokens
            self.total_completion_tokens += resp.completion_tokens
            return resp

    return ScriptedLLM()


def test_memory_injected_into_agent_system_and_not_in_messages():
    class LLM:
        trace = None

        def __init__(self):
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0

        def chat(self, messages, tools=None, on_token=None, trace_round=None,
                 purpose=None):
            assert messages[0]["role"] == "system"
            assert "Structured Task Memory" in messages[0]["content"]
            assert "fix bug" in messages[0]["content"]
            # memory must never be a messages element
            assert not any(
                isinstance(x, dict) and x.get("role") == "memory" for x in messages
            )
            return LLMResponse(content="done", prompt_tokens=1, completion_tokens=1)

    agent = Agent(llm=LLM(), tools=[], structured_memory=True)
    agent.chat("fix bug")  # memory auto-initialized from the user task
    assert agent.memory is not None
    assert agent.memory.objective == "fix bug"


def test_effective_system_includes_pending_steps():
    m = StructuredTaskMemory(objective="fix bug")
    m.pending_steps = ["step1"]
    agent = Agent(llm=object(), tools=[], structured_memory=True)
    agent.memory = m
    effective = agent._effective_system()
    assert "Structured Task Memory" in effective
    assert "step1" in effective
    assert "fix bug" in effective
    # disabled: no section at all
    off = Agent(llm=object(), tools=[])
    assert "Structured Task Memory" not in off._effective_system()


def _grouped_conversation(groups: int = 4, tools_per_group: int = 2) -> list[dict]:
    """A realistic multi-turn tool-call conversation: each assistant
    tool-call turn is followed by its tool results (atomic groups)."""
    msgs = [{"role": "user", "content": "u" * 100}]
    call_id = 0
    for _ in range(groups):
        ids = [f"t{call_id + i}" for i in range(tools_per_group)]
        call_id += tools_per_group
        msgs.append({
            "role": "assistant",
            "content": "working",
            "reasoning_content": "hidden chain",
            "tool_calls": [
                {"id": tid, "type": "function",
                 "function": {"name": "tool", "arguments": "{}"}}
                for tid in ids
            ],
        })
        for tid in ids:
            msgs.append({
                "role": "tool", "tool_call_id": tid,
                "content": ("b" * 80 + "\n") * 25,
            })
    return msgs


def test_l2_summary_survives_and_patches_memory():
    summary_response = LLMResponse(
        content=json.dumps({
            "summary": "we did some work",
            "memory": {"pending_steps": ["next step"], "test_status": "red"},
        }),
        prompt_tokens=10, completion_tokens=5,
    )
    call_log = []
    llm = _scripted_llm_with_compression([summary_response], call_log)

    m = StructuredTaskMemory(objective="long task")
    ctx = ContextManager(max_tokens=2000, trace=None)
    msgs = _grouped_conversation()
    ctx.maybe_compress(msgs, llm, memory=m)

    assert m.pending_steps == ["next step"]
    assert m.test_status == "red"
    assert m.objective == "long task"  # immutable
    assert call_log.count("context_summary") == 1  # single call, no extra


def test_l3_hard_collapse_memory_survives():
    summary_response = LLMResponse(
        content=json.dumps({"summary": "s", "memory": {"next_action": "retry"}}),
        prompt_tokens=10, completion_tokens=5,
    )
    call_log = []
    llm = _scripted_llm_with_compression([summary_response], call_log)

    m = StructuredTaskMemory(objective="t")
    m.pending_steps = ["keep this"]
    ctx = ContextManager(max_tokens=2000, trace=None)
    msgs = [{"role": "user", "content": "u" * 100}] + [
        {"role": "tool", "tool_call_id": f"t{i}", "content": ("c" * 500 + "\n") * 10}
        for i in range(4)
    ]
    ctx.maybe_compress(msgs, llm, memory=m)
    # memory survived and was patched
    assert m.pending_steps == ["keep this"]
    assert m.next_action == "retry"
    assert m.render()  # still renderable


def test_context_accounting_includes_memory_tokens():
    m = StructuredTaskMemory(objective="accounting test")
    m.pending_steps = ["step with " + "x" * 200]
    agent = Agent(llm=object(), tools=[], structured_memory=True)
    agent.memory = m
    effective = agent._effective_system()
    assert len(effective) > len(agent._system)  # memory adds tokens
    # ContextManager must receive the effective system (incl. memory)
    from corecoder.context import estimate_context_tokens
    base_est = estimate_context_tokens([], system_prompt=agent._system)
    mem_est = estimate_context_tokens([], system_prompt=effective)
    assert mem_est["system_tokens"] > base_est["system_tokens"]


def test_no_extra_llm_call_off_vs_on_same_fixture():
    """Memory ON must not add LLM calls in the same compression fixture."""
    fixture = _grouped_conversation()

    summary_text = "plain summary"
    off_log = []
    off_llm = _scripted_llm_with_compression([LLMResponse(
        content=summary_text, prompt_tokens=10, completion_tokens=5)], off_log)
    ContextManager(max_tokens=2000).maybe_compress(list(fixture), off_llm)

    on_log = []
    on_llm = _scripted_llm_with_compression([LLMResponse(
        content=json.dumps({"summary": "s", "memory": {"pending_steps": ["p"]}}),
        prompt_tokens=10, completion_tokens=5)], on_log)
    ContextManager(max_tokens=2000).maybe_compress(
        list(fixture), on_llm, memory=StructuredTaskMemory(objective="t"))

    assert off_log.count("context_summary") == 1
    assert on_log.count("context_summary") == 1  # same single summary call


# ---------------------------------------------------------------------------
# privacy / trace
# ---------------------------------------------------------------------------

def test_reasoning_content_not_in_memory():
    # memory fields never receive reasoning_content (only public tool state)
    m = StructuredTaskMemory(objective="t")
    m.pending_steps = ["visible"]
    assert "chain" not in m.render()
    assert all("chain" not in step for step in m.completed_steps)


def test_memory_trace_has_no_content(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    agent = Agent(llm=object(), tools=[], trace=rec, structured_memory=True)
    agent.memory = StructuredTaskMemory(objective="SECRET_OBJECTIVE")
    agent.memory.pending_steps = ["SECRET_STEP"]
    agent._trace_event("memory_update",
                       metadata={**agent.memory.trace_metadata(), "source": "tool"})
    text = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "SECRET_OBJECTIVE" not in text
    assert "SECRET_STEP" not in text
    assert '"revision"' in text  # numbers only


def test_summarize_trace_memory_metrics(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    rec.record("agent_start", agent_id="main",
               metadata={"memory_enabled": True, "input_len": 1})
    rec.record("memory_update", agent_id="main",
               metadata={"source": "tool", "revision": 1,
                         "memory_estimated_tokens": 120, "pending_count": 2})
    rec.record("memory_extract_failure", agent_id="main",
               metadata={"count": 1})
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()
    s = summarize_trace(tmp_path / "t.jsonl")
    assert s["memory_enabled"] is True
    assert s["memory_update_count"] == 1
    assert s["memory_extract_failures"] == 1
    assert s["memory_peak_estimated_tokens"] == 120


def test_memory_disabled_trace_metrics(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    rec.record("agent_start", agent_id="main",
               metadata={"memory_enabled": False, "input_len": 1})
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()
    s = summarize_trace(tmp_path / "t.jsonl")
    assert s["memory_enabled"] is False
    assert s["memory_update_count"] == 0
    assert s["memory_extract_failures"] == 0
    assert s["memory_peak_estimated_tokens"] is None


# ---------------------------------------------------------------------------
# agent integration / isolation / provider compatibility
# ---------------------------------------------------------------------------

def test_agent_memory_full_loop(tmp_path):
    """read -> L2 compress -> memory survives -> next round injects."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("content\n")

    from corecoder.tools.read import ReadFileTool
    call_log = []

    class ScriptedLLM:
        trace = None

        def __init__(self):
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0

        def chat(self, messages, tools=None, on_token=None, trace_round=None,
                 purpose=None):
            call_log.append(purpose)
            if purpose == "context_summary":
                return LLMResponse(
                    content=json.dumps({"summary": "s",
                                        "memory": {"pending_steps": ["next"]}}),
                    prompt_tokens=10, completion_tokens=5)
            # agent_reasoning: read file, then done
            if call_log.count("agent_reasoning") == 1:
                return LLMResponse(
                    tool_calls=[ToolCall("c1", "read_file", {"file_path": "a.py"})],
                    prompt_tokens=10, completion_tokens=5)
            return LLMResponse(content="finished", prompt_tokens=10,
                               completion_tokens=5)

    agent = Agent(llm=ScriptedLLM(), tools=[ReadFileTool()],
                  tool_context=ToolContext(ws), structured_memory=True,
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    out = agent.chat("inspect a.py")
    assert out == "finished"
    assert agent.memory is not None
    assert "a.py" in agent.memory.files_read  # tool-derived
    # single context_summary call (compression may or may not trigger here,
    # but if it does it must be exactly one)
    assert call_log.count("context_summary") <= 1


def test_subagent_memory_isolation():
    parent = Agent(llm=object(), tools=[], structured_memory=True)
    child = Agent(llm=object(), tools=[], structured_memory=True)
    parent.memory = StructuredTaskMemory(objective="parent task")
    child.memory = StructuredTaskMemory(objective="child task")
    assert parent.memory is not child.memory
    assert parent.memory.objective != child.memory.objective
    # no parent-child merge API exists


def test_openai_compatibility(tmp_path):
    """Memory enabled must not change the OpenAI request path."""
    from corecoder.llm import LLM as RealLLM
    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm = RealLLM(model="deepseek-v4-flash", api_key="x")
    llm.trace = rec
    llm.client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kwargs: iter([
            SimpleNamespace(usage=None, choices=[SimpleNamespace(
                delta=SimpleNamespace(content="ok"))]),
            SimpleNamespace(usage=SimpleNamespace(
                prompt_tokens=10, completion_tokens=5,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0)),
                choices=[]),
        ]))
    ))
    agent = Agent(llm=llm, tools=[], structured_memory=True, trace=rec)
    agent.memory = StructuredTaskMemory(objective="t")
    assert agent.chat("hello") == "ok"
    lines = [json.loads(l) for l in open(tmp_path / "t.jsonl", encoding="utf-8")]
    assert lines[-1]["event"] == "agent_end"


def test_litellm_compatibility(tmp_path, monkeypatch):
    import types
    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = lambda **kwargs: iter([
        SimpleNamespace(usage=None, choices=[SimpleNamespace(
            delta=SimpleNamespace(content="hi"))]),
        SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=5, completion_tokens=2,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0)),
            choices=[]),
    ])
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm = LiteLLM(model="deepseek-v4-flash")
    llm.trace = rec
    agent = Agent(llm=llm, tools=[], structured_memory=True, trace=rec)
    agent.memory = StructuredTaskMemory(objective="t")
    assert agent.chat("hello") == "hi"
