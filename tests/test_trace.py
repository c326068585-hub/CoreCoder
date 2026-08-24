"""Tests for Phase 0 tracing: TraceRecorder / TraceRedactor / events /
summarize_trace, plus Agent/LLM/Context integration."""

import json
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from corecoder.agent import Agent
from corecoder.context import ContextManager
from corecoder.llm import LLM, LiteLLM, LLMResponse, ToolCall
from corecoder.tools.base import ConcurrencyMode, Tool
from corecoder.tools.context import ToolContext
from corecoder.trace import (
    TraceRecorder,
    TraceRedactor,
    classify_tool_result,
    summarize_trace,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def read_lines(path):
    """Read a JSONL file back as a list of event dicts."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class RecordingTool(Tool):
    description = "Test tool"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, name, mode, events, delay=0.0):
        self.name = name
        self.concurrency_mode = mode
        self.events = events
        self.delay = delay

    def execute(self, **kwargs):
        self.events.append(("start", self.name))
        import time
        time.sleep(self.delay)
        self.events.append(("end", self.name))
        return self.name


class ScriptedLLM:
    """Fake LLM returning scripted responses; records no trace events itself
    (the real LLM classes do that; this isolates Agent-side tracing)."""

    trace = None

    def __init__(self, responses):
        self.responses = list(responses)
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls = 0

    def chat(self, messages, tools=None, on_token=None, trace_round=None):
        resp = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        self.total_prompt_tokens += resp.prompt_tokens
        self.total_completion_tokens += resp.completion_tokens
        return resp


# OpenAI streaming chunk stubs (mirrors tests/test_litellm.py)
class _Usage:
    def __init__(self, p, c):
        self.prompt_tokens = p
        self.completion_tokens = c


class _FunctionDelta:
    def __init__(self, name=None, arguments=None):
        self.name = name
        self.arguments = arguments


class _ToolCallDelta:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = _FunctionDelta(name, arguments)


class _Delta:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Choice:
    def __init__(self, delta):
        self.delta = delta


class _Chunk:
    def __init__(self, usage=None, choices=None):
        self.usage = usage
        self.choices = choices or []


# ---------------------------------------------------------------------------
# Basic
# ---------------------------------------------------------------------------

def test_jsonl_roundtrip_and_seq(tmp_path):
    path = tmp_path / "t.jsonl"
    rec = TraceRecorder(path)
    rec.record("round_start", round=1)
    rec.record("tool_end", round=1, tool_call_id="c1", tool_name="read_file",
               latency_ms=1.5, status="ok", output_len=10)
    rec.record("llm_end", round=2, model="m", prompt_tokens=10,
               completion_tokens=5, cost_usd=0.001)
    rec.close()

    lines = read_lines(path)
    assert [ev["event"] for ev in lines] == ["trace_start", "round_start", "tool_end", "llm_end"]
    seqs = [ev["seq"] for ev in lines]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert all(ev["trace_id"] == rec.trace_id for ev in lines)
    tool = lines[2]
    assert tool["tool_call_id"] == "c1" and tool["tool_name"] == "read_file"
    assert tool["status"] == "ok" and tool["round"] == 1


def test_event_schema_required_fields(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    rec.record("llm_end", round=3, model="m", prompt_tokens=1, completion_tokens=1,
               latency_ms=5.0, cost_usd=0.0001, tool_call_id="c", tool_name="t",
               tool_args_hash="sha256:x", status="ok", error_category=None,
               output_len=7, output_preview="abc", metadata={"k": 1})
    rec.close()
    ev = read_lines(tmp_path / "t.jsonl")[1]
    for key in ("trace_id", "seq", "timestamp", "round", "event"):
        assert key in ev
    assert ev["model"] == "m" and ev["latency_ms"] == 5.0
    assert ev["prompt_tokens"] == 1 and ev["completion_tokens"] == 1
    assert ev["cost_usd"] == 0.0001
    assert ev["tool_call_id"] == "c" and ev["tool_args_hash"] == "sha256:x"
    assert ev["output_len"] == 7 and ev["output_preview"] == "abc"
    assert ev["metadata"] == {"k": 1}
    # unset fields are omitted, not null
    assert "error_category" not in ev


def test_disabled_recorder_is_noop(tmp_path):
    rec = TraceRecorder()
    assert rec.enabled is False
    rec.record("llm_end", model="m", prompt_tokens=1)  # must not raise
    rec.record("tool_end")
    assert not (tmp_path / "t.jsonl").exists()
    assert rec.trace_id  # id is generated regardless


def test_agent_behavior_unchanged_when_trace_disabled():
    events = []
    tool = RecordingTool("read-a", ConcurrencyMode.READ_ONLY, events, 0.01)
    agent = Agent(llm=object(), tools=[tool])
    results = agent._exec_tools_safely([ToolCall("c1", "read-a", {})])
    assert results == ["read-a"]


def test_agent_trace_enabled_same_results(tmp_path):
    events = []
    tool = RecordingTool("read-a", ConcurrencyMode.READ_ONLY, events, 0.01)
    agent = Agent(llm=object(), tools=[tool],
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    results = agent._exec_tools_safely([ToolCall("c1", "read-a", {})])
    assert results == ["read-a"]


def test_trace_does_not_change_parallel_semantics(tmp_path):
    events = []
    tools = [
        RecordingTool("r-a", ConcurrencyMode.READ_ONLY, events, 0.05),
        RecordingTool("r-b", ConcurrencyMode.READ_ONLY, events, 0.05),
    ]
    agent = Agent(llm=object(), tools=tools, trace=TraceRecorder(tmp_path / "t.jsonl"))
    results = agent._exec_tools_safely([
        ToolCall("c1", "r-a", {}),
        ToolCall("c2", "r-b", {}),
    ])
    assert results == ["r-a", "r-b"]

    lines = read_lines(tmp_path / "t.jsonl")
    starts = [i for i, ev in enumerate(lines) if ev["event"] == "tool_start"]
    ends = [i for i, ev in enumerate(lines) if ev["event"] == "tool_end"]
    assert len(starts) == 2 and len(ends) == 2
    # both tool_start events land before either tool_end -> still parallel
    assert max(starts) < min(ends)


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------

def test_concurrent_writes(tmp_path):
    path = tmp_path / "t.jsonl"
    rec = TraceRecorder(path)
    n_threads, per = 8, 50

    def worker(tid):
        for i in range(per):
            rec.record("tool_end", round=1, tool_name=f"t{tid}",
                       tool_call_id=f"{tid}-{i}", latency_ms=1.0)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rec.close()

    lines = read_lines(path)
    assert len(lines) == 1 + n_threads * per  # trace_start + all events
    seqs = [ev["seq"] for ev in lines]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)  # unique + ordered
    names = [ev["tool_name"] for ev in lines[1:]]
    assert {n: names.count(n) for n in set(names)} == {f"t{t}": per for t in range(n_threads)}


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

def test_redact_text_common_credentials():
    r = TraceRedactor.redact_text
    assert "sk-1234567890abcdef" not in r("key is sk-1234567890abcdef")
    assert r("api_key=sk-1234567890abcdef") == "api_key=***"
    assert r("password=hunter2") == "password=***"
    assert r("token=abc123") == "token=***"
    assert r("secret=s3cr3t") == "secret=***"
    # bearer token inside an authorization header gets double-masked (safe:
    # both "Bearer" and the token are scrubbed)
    assert r("authorization: Bearer xyz789") == "authorization: *** ***"
    assert "xyz789" not in r("authorization: Bearer xyz789")
    assert "hunter2" not in r("password=hunter2")


def test_redact_json_strings():
    r = TraceRedactor.redact_text
    text = '{"api_key": "sk-abcdef0123456789", "cmd": "echo hi"}'
    out = r(text)
    assert "sk-abcdef0123456789" not in out
    assert "echo hi" in out  # non-secret content untouched


def test_bash_command_not_recorded(tmp_path):
    from corecoder.tools import get_tool
    agent = Agent(llm=object(), tools=[get_tool("bash")],
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    agent._exec_tools_safely([ToolCall("c1", "bash", {"command": "pwd # trace-no-command"})])
    text = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "trace-no-command" not in text
    assert "sha256:" in text  # args_hash recorded instead


def test_tool_output_preview_redacts_secrets(tmp_path):
    class LeakyTool(Tool):
        name = "leaky"
        description = "leaks"
        parameters = {"type": "object", "properties": {}, "required": []}
        concurrency_mode = ConcurrencyMode.READ_ONLY

        def execute(self, **kwargs):
            return "result api_key=sk-abcdef1234567890 done"

    agent = Agent(llm=object(), tools=[LeakyTool()],
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    agent._exec_tools_safely([ToolCall("c1", "leaky", {})])
    text = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "sk-abcdef1234567890" not in text
    assert "api_key=***" in text


# ---------------------------------------------------------------------------
# Tool events
# ---------------------------------------------------------------------------

class OkTool(Tool):
    name = "ok"
    description = "ok tool"
    parameters = {"type": "object", "properties": {}, "required": []}
    concurrency_mode = ConcurrencyMode.READ_ONLY

    def execute(self, **kwargs):
        return "fine result"


class BadTool(Tool):
    name = "bad"
    description = "bad tool"
    parameters = {"type": "object", "properties": {}, "required": []}
    concurrency_mode = ConcurrencyMode.READ_ONLY

    def execute(self, **kwargs):
        raise RuntimeError("boom")


def test_tool_success_and_failure_events(tmp_path):
    agent = Agent(llm=object(), tools=[OkTool(), BadTool()],
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    results = agent._exec_tools_safely([
        ToolCall("c1", "ok", {}),
        ToolCall("c2", "bad", {}),
    ])
    assert results[0] == "fine result"
    assert results[1].startswith("Error executing bad:")

    lines = read_lines(tmp_path / "t.jsonl")
    ok_start = next(ev for ev in lines if ev["event"] == "tool_start" and ev["tool_call_id"] == "c1")
    assert ok_start["tool_args_hash"].startswith("sha256:")
    ok_end = next(ev for ev in lines if ev["event"] == "tool_end" and ev["tool_call_id"] == "c1")
    assert ok_end["status"] == "ok"
    assert ok_end["output_len"] == len("fine result")
    assert ok_end["latency_ms"] is not None and ok_end["latency_ms"] >= 0

    bad_end = next(ev for ev in lines if ev["event"] == "tool_end" and ev["tool_call_id"] == "c2")
    assert bad_end["status"] == "error"
    assert bad_end["error_category"] == "exec_error"

    errs = [ev for ev in lines if ev["event"] == "error"]
    assert len(errs) == 1
    assert errs[0]["tool_name"] == "bad" and errs[0]["error_category"] == "exec_error"


def test_classify_tool_result():
    assert classify_tool_result("ok output") == ("ok", None)
    assert classify_tool_result("Error: unknown tool 'x'") == ("error", "unknown_tool")
    assert classify_tool_result("Error: bad arguments for x: y") == ("error", "bad_args")
    assert classify_tool_result("Blocked: rm -rf /") == ("blocked", "approval_blocked")
    assert classify_tool_result("User denied: rm -rf /") == ("denied", "approval_denied")
    assert classify_tool_result("Error executing x: boom") == ("error", "exec_error")
    assert classify_tool_result("Sub-agent error: oops") == ("error", "subagent_error")
    assert classify_tool_result("Error: file not found") == ("error", "tool_error")
    assert classify_tool_result("Invalid regex: [") == ("error", "tool_error")


# ---------------------------------------------------------------------------
# Approval events
# ---------------------------------------------------------------------------

def test_approval_denied_recorded_without_command(tmp_path):
    from corecoder.tools import get_tool

    def handler(req):
        return False  # deny

    agent = Agent(llm=object(), tools=[get_tool("bash")], approval_handler=handler,
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    results = agent._exec_tools_safely(
        [ToolCall("c1", "bash", {"command": "rm -rf /tmp/cc-trace-xyz"})]
    )
    assert results[0].startswith("User denied:")

    lines = read_lines(tmp_path / "t.jsonl")
    approvals = [ev for ev in lines if ev["event"] == "approval"]
    assert len(approvals) == 1
    assert approvals[0]["tool_name"] == "bash"
    assert approvals[0]["status"] == "denied"
    assert approvals[0]["metadata"]["risk_level"] == "high"
    text = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "rm -rf /tmp/cc-trace-xyz" not in text  # command never recorded
    # tool_end carries the denied status but no preview
    tool_end = next(ev for ev in lines if ev["event"] == "tool_end")
    assert tool_end["status"] == "denied"
    assert "output_preview" not in tool_end


def test_approval_blocked_without_handler_recorded(tmp_path):
    from corecoder.tools import get_tool
    agent = Agent(llm=object(), tools=[get_tool("bash")],
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    results = agent._exec_tools_safely(
        [ToolCall("c1", "bash", {"command": "rm -rf /tmp/cc-trace-xyz"})]
    )
    assert results[0].startswith("Blocked:")

    lines = read_lines(tmp_path / "t.jsonl")
    approvals = [ev for ev in lines if ev["event"] == "approval"]
    assert len(approvals) == 1
    assert approvals[0]["status"] == "blocked"
    assert "rm -rf /tmp/cc-trace-xyz" not in (tmp_path / "t.jsonl").read_text()


# ---------------------------------------------------------------------------
# LLM events (OpenAI + LiteLLM paths)
# ---------------------------------------------------------------------------

def make_openai_llm(rec, scripted_streams):
    llm = LLM(model="deepseek-chat", api_key="sk-test")
    llm.trace = rec
    calls = {"n": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            return scripted_streams[min(calls["n"], len(scripted_streams)) - 1]

    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    return llm, calls


def test_llm_openai_path_records_events(tmp_path):
    path = tmp_path / "t.jsonl"
    rec = TraceRecorder(path)
    llm, _ = make_openai_llm(rec, [iter([
        _Chunk(choices=[_Choice(_Delta(content="hel"))]),
        _Chunk(choices=[_Choice(_Delta(content="lo"))]),
        _Chunk(usage=_Usage(20, 8)),
    ])])

    resp = llm.chat([{"role": "user", "content": "hi"}], trace_round=2)

    assert resp.content == "hello"
    assert resp.prompt_tokens == 20 and resp.completion_tokens == 8
    lines = read_lines(path)
    start = next(ev for ev in lines if ev["event"] == "llm_start")
    end = next(ev for ev in lines if ev["event"] == "llm_end")
    assert start["model"] == "deepseek-chat" and start["round"] == 2
    assert start["metadata"]["messages"] == 1 and start["metadata"]["tools"] == 0
    assert end["prompt_tokens"] == 20 and end["completion_tokens"] == 8
    assert end["latency_ms"] is not None and end["latency_ms"] >= 0
    assert end["cost_usd"] is not None and end["cost_usd"] > 0  # deepseek-chat in table
    assert end["metadata"]["tool_call_count"] == 0


def test_llm_openai_path_tool_call_count(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm, _ = make_openai_llm(rec, [iter([
        _Chunk(choices=[_Choice(_Delta(tool_calls=[
            _ToolCallDelta(0, id="call_1", name="read_file")]))]),
        _Chunk(choices=[_Choice(_Delta(tool_calls=[
            _ToolCallDelta(0, arguments='{"file_path": "a.py"}')]))]),
        _Chunk(usage=_Usage(30, 12)),
    ])])
    resp = llm.chat([{"role": "user", "content": "hi"}], trace_round=1)
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    end = next(ev for ev in read_lines(tmp_path / "t.jsonl") if ev["event"] == "llm_end")
    assert end["metadata"]["tool_call_count"] == 1


def test_llm_openai_retry_records_event(tmp_path, monkeypatch):
    import httpx
    from openai import RateLimitError
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)  # skip backoff
    rec = TraceRecorder(tmp_path / "t.jsonl")
    calls = {"n": 0}

    def rate_limit_error():
        request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
        return RateLimitError(
            "rate limited", response=httpx.Response(429, request=request), body=None
        )

    class FakeCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise rate_limit_error()
            return iter([_Chunk(usage=_Usage(5, 3))])

    llm = LLM(model="deepseek-chat", api_key="sk-test")
    llm.trace = rec
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    resp = llm.chat([{"role": "user", "content": "hi"}], trace_round=1)
    assert calls["n"] == 2  # retried exactly once, behavior unchanged
    assert resp.prompt_tokens == 5

    retries = [ev for ev in read_lines(tmp_path / "t.jsonl") if ev["event"] == "llm_retry"]
    assert len(retries) == 1
    assert retries[0]["status"] == "rate_limit"
    assert retries[0]["metadata"] == {"attempt": 1, "max_retries": 3}
    assert retries[0]["round"] == 1


def test_llm_litellm_path_records_events_and_retry(tmp_path, monkeypatch):
    fake_litellm = types.ModuleType("litellm")
    calls = {"n": 0}

    def fake_completion(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("rate_limit hit")
        return iter([_Chunk(usage=_Usage(11, 4))])

    fake_litellm.completion = fake_completion
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)

    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm = LiteLLM(model="deepseek-chat")
    llm.trace = rec

    resp = llm.chat([{"role": "user", "content": "hi"}], trace_round=1)
    assert calls["n"] == 2
    assert resp.prompt_tokens == 11 and resp.completion_tokens == 4

    lines = read_lines(tmp_path / "t.jsonl")
    retries = [ev for ev in lines if ev["event"] == "llm_retry"]
    assert len(retries) == 1
    assert retries[0]["status"] == "rate_limit"
    end = next(ev for ev in lines if ev["event"] == "llm_end")
    assert end["prompt_tokens"] == 11 and end["cost_usd"] is not None


def test_llm_unknown_model_cost_is_none(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm, _ = make_openai_llm(rec, [iter([_Chunk(usage=_Usage(5, 2))])])
    llm.model = "some-custom-model"  # not in pricing table
    llm.chat([{"role": "user", "content": "hi"}], trace_round=1)
    end = next(ev for ev in read_lines(tmp_path / "t.jsonl") if ev["event"] == "llm_end")
    assert end.get("cost_usd") is None  # omitted from JSONL (None fields are dropped)


# ---------------------------------------------------------------------------
# Compression events
# ---------------------------------------------------------------------------

def _tool_msg(text):
    return {"role": "tool", "tool_call_id": "t", "content": text}


def _user_msg(text):
    return {"role": "user", "content": text}


def test_compression_events_all_layers(tmp_path):
    """Force each compression layer deterministically and verify events."""
    # Layer 1 (tool_snip): 2 multi-line tool outputs just past the 50% mark.
    rec = TraceRecorder(tmp_path / "snip.jsonl")
    ctx = ContextManager(max_tokens=2000, trace=rec)  # snip>1000, sum>1400, collapse>1800
    msgs = [
        _user_msg("msg " + "z" * 50),
        _tool_msg(("a" * 100 + "\n") * 16),  # 1616 chars, 16 lines
        _user_msg("msg " + "z" * 50),
        _tool_msg(("a" * 100 + "\n") * 16),
    ]
    ctx.maybe_compress(msgs, None, trace_round=1)
    layers = [ev["metadata"]["layer"] for ev in read_lines(tmp_path / "snip.jsonl")
              if ev["event"] == "context_compress"]
    assert layers == ["tool_snip"]  # summarize needs len>10, collapse needs len>4

    # Layer 2 (summarize): 24 messages; after snip still above the 70% mark.
    rec2 = TraceRecorder(tmp_path / "sum.jsonl")
    ctx2 = ContextManager(max_tokens=2000, trace=rec2)
    msgs2 = []
    for i in range(12):
        msgs2.append(_user_msg(f"msg {i} " + "z" * 50))
        msgs2.append(_tool_msg(("b" * 80 + "\n") * 25))  # 2025 chars, 25 lines
    ctx2.maybe_compress(msgs2, None, trace_round=2)
    layers2 = [ev["metadata"]["layer"] for ev in read_lines(tmp_path / "sum.jsonl")
               if ev["event"] == "context_compress"]
    assert "summarize" in layers2

    # Layer 3 (hard_collapse): 8 messages with huge lines so post-snip content
    # stays above the 90% mark while summarize is skipped (len <= 10).
    rec3 = TraceRecorder(tmp_path / "col.jsonl")
    ctx3 = ContextManager(max_tokens=2000, trace=rec3)
    msgs3 = []
    for i in range(4):
        msgs3.append(_user_msg(f"msg {i} " + "z" * 50))
        msgs3.append(_tool_msg(("c" * 500 + "\n") * 10))  # 5010 chars, 10 lines
    ctx3.maybe_compress(msgs3, None, trace_round=3)
    layers3 = [ev["metadata"]["layer"] for ev in read_lines(tmp_path / "col.jsonl")
               if ev["event"] == "context_compress"]
    assert "hard_collapse" in layers3

    # every compress event must carry layer + monotonic before/after tokens
    all_events = (
        read_lines(tmp_path / "snip.jsonl")
        + read_lines(tmp_path / "sum.jsonl")
        + read_lines(tmp_path / "col.jsonl")
    )
    comps = [ev for ev in all_events if ev["event"] == "context_compress"]
    for ev in comps:
        assert set(ev["metadata"]) == {"layer", "before_tokens", "after_tokens"}
        assert ev["metadata"]["before_tokens"] >= ev["metadata"]["after_tokens"]


def test_no_compression_no_events(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    ctx = ContextManager(max_tokens=10_000, trace=rec)
    msgs = [{"role": "user", "content": "small"}, {"role": "assistant", "content": "ok"}]
    assert ctx.maybe_compress(msgs, None) is False
    lines = read_lines(tmp_path / "t.jsonl")
    assert [ev["event"] for ev in lines] == ["trace_start"]


# ---------------------------------------------------------------------------
# Agent integration: full event flow
# ---------------------------------------------------------------------------

def test_agent_chat_emits_full_event_flow(tmp_path):
    from corecoder.tools.read import ReadFileTool
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello trace\n")

    llm = ScriptedLLM([
        LLMResponse(tool_calls=[ToolCall("call_1", "read_file", {"file_path": "a.txt"})],
                    prompt_tokens=10, completion_tokens=5),
        LLMResponse(content="done reading", prompt_tokens=10, completion_tokens=5),
    ])
    agent = Agent(llm=llm, tools=[ReadFileTool()],
                  tool_context=ToolContext(ws),
                  trace=TraceRecorder(tmp_path / "t.jsonl"))
    out = agent.chat("read a.txt")
    assert out == "done reading"

    lines = read_lines(tmp_path / "t.jsonl")
    events = [ev["event"] for ev in lines]
    assert events[0] == "trace_start"
    assert events[1] == "agent_start"
    assert events[-1] == "agent_end"
    assert "round_start" in events and "round_end" in events
    assert "batch_start" in events and "batch_end" in events
    assert "tool_start" in events and "tool_end" in events

    batch = next(ev for ev in lines if ev["event"] == "batch_start")
    assert batch["metadata"] == {"parallel": False, "batch_size": 1, "conflict_barrier": False}
    tool_end = next(ev for ev in lines if ev["event"] == "tool_end")
    assert tool_end["tool_name"] == "read_file" and tool_end["status"] == "ok"

    agent_end = lines[-1]
    assert agent_end["status"] == "ok"

    # scheduler semantics untouched: messages identical to untraced run
    llm2 = ScriptedLLM([
        LLMResponse(tool_calls=[ToolCall("call_1", "read_file", {"file_path": "a.txt"})],
                    prompt_tokens=10, completion_tokens=5),
        LLMResponse(content="done reading", prompt_tokens=10, completion_tokens=5),
    ])
    agent2 = Agent(llm=llm2, tools=[ReadFileTool()], tool_context=ToolContext(ws))
    assert agent2.chat("read a.txt") == "done reading"
    assert agent2.messages == agent.messages


def test_agent_end_error_path(tmp_path):
    class ExplodingLLM:
        trace = None

        def chat(self, messages, tools=None, on_token=None, trace_round=None):
            raise RuntimeError("llm exploded")

    agent = Agent(llm=ExplodingLLM(), tools=[], trace=TraceRecorder(tmp_path / "t.jsonl"))
    with pytest.raises(RuntimeError, match="llm exploded"):
        agent.chat("hi")

    lines = read_lines(tmp_path / "t.jsonl")
    errs = [ev for ev in lines if ev["event"] == "error"]
    assert len(errs) == 1
    assert errs[0]["error_category"] == "agent_exception"
    assert errs[0]["metadata"]["error_type"] == "RuntimeError"
    assert lines[-1]["event"] == "agent_end" and lines[-1]["status"] == "error"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def test_summarize_metrics(tmp_path):
    path = tmp_path / "t.jsonl"
    rec = TraceRecorder(path)
    rec.record("llm_end", round=1, model="deepseek-chat", prompt_tokens=100,
               completion_tokens=50, cost_usd=0.0001, latency_ms=200.0,
               metadata={"tool_call_count": 1})
    rec.record("llm_end", round=2, model="deepseek-chat", prompt_tokens=200,
               completion_tokens=100, cost_usd=0.0002, latency_ms=300.0,
               metadata={"tool_call_count": 0})
    rec.record("llm_retry", round=1, model="deepseek-chat", status="rate_limit",
               metadata={"attempt": 1})
    rec.record("tool_end", round=1, tool_call_id="c1", tool_name="read_file",
               latency_ms=10.0, status="ok", output_len=5)
    rec.record("tool_end", round=1, tool_call_id="c2", tool_name="bash",
               latency_ms=20.0, status="ok", output_len=5)
    rec.record("tool_end", round=2, tool_call_id="c3", tool_name="read_file",
               latency_ms=30.0, status="error", error_category="exec_error")
    rec.record("error", round=2, tool_call_id="c3", tool_name="read_file",
               error_category="exec_error")
    rec.record("context_compress", round=2,
               metadata={"layer": "tool_snip", "before_tokens": 90000, "after_tokens": 30000})
    rec.record("context_compress", round=2,
               metadata={"layer": "summarize", "before_tokens": 30000, "after_tokens": 10000})
    rec.record("approval", round=1, tool_name="bash", status="denied",
               metadata={"risk_level": "high"})
    rec.record("batch_end", round=1, metadata={"parallel": True, "batch_size": 2})
    rec.record("batch_end", round=2, metadata={"parallel": False, "batch_size": 1})
    rec.close()

    s = summarize_trace(path)
    assert s["events"] == 13
    assert s["rounds"] == 2
    assert s["llm_calls"] == 2
    assert s["tool_calls"] == 3
    assert s["tool_calls_by_name"] == {"read_file": 2, "bash": 1}
    assert s["prompt_tokens"] == 300
    assert s["completion_tokens"] == 150
    assert s["total_tokens"] == 450
    assert s["estimated_cost"] == pytest.approx(0.0003)
    assert s["llm_latency_ms"] == 500.0
    assert s["tool_latency_ms"] == 60.0
    assert s["retry_count"] == 1
    assert s["compression_count"] == 2
    assert s["compression_by_layer"] == {"tool_snip": 1, "summarize": 1}
    assert s["approval_count"] == 1
    assert s["parallel_batches"] == 1
    assert s["serial_batches"] == 1
    assert s["errors"]["count"] == 1
    assert s["errors"]["by_category"] == {"exec_error": 1}
    assert len(s["errors"]["first"]) == 1
    assert s["malformed_lines"] == 0


def test_summarize_empty_file(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("", encoding="utf-8")
    s = summarize_trace(path)
    assert s["llm_calls"] == 0 and s["tool_calls"] == 0
    assert s["total_tokens"] == 0
    assert s["estimated_cost"] is None
    assert s["errors"]["count"] == 0
    assert s["malformed_lines"] == 0


def test_summarize_skips_malformed_lines(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(
        '{"event": "tool_end", "tool_name": "read_file", "latency_ms": 5.0}\n'
        "this is not json\n"
        '{"event": "llm_end", "prompt_tokens": 10, "completion_tokens": 2}\n',
        encoding="utf-8",
    )
    s = summarize_trace(path)
    assert s["tool_calls"] == 1
    assert s["llm_calls"] == 1
    assert s["malformed_lines"] == 1
    assert s["estimated_cost"] is None  # no cost_usd present


def test_summarize_aggregates_agent_run(tmp_path):
    """End-to-end: run a traced agent (real LLM path with a fake client),
    then aggregate its own trace."""
    from corecoder.tools.read import ReadFileTool
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello trace\n")
    path = tmp_path / "run.jsonl"

    rec = TraceRecorder(path)
    llm, _ = make_openai_llm(rec, [
        iter([
            _Chunk(choices=[_Choice(_Delta(tool_calls=[
                _ToolCallDelta(0, id="call_1", name="read_file")]))]),
            _Chunk(choices=[_Choice(_Delta(tool_calls=[
                _ToolCallDelta(0, arguments='{"file_path": "a.txt"}')]))]),
            _Chunk(usage=_Usage(10, 5)),
        ]),
        iter([
            _Chunk(choices=[_Choice(_Delta(content="done"))]),
            _Chunk(usage=_Usage(10, 5)),
        ]),
    ])
    agent = Agent(llm=llm, tools=[ReadFileTool()],
                  tool_context=ToolContext(ws), trace=rec)
    assert agent.chat("read a.txt") == "done"

    s = summarize_trace(path)
    assert s["llm_calls"] == 2
    assert s["tool_calls"] == 1
    assert s["tool_calls_by_name"] == {"read_file": 1}
    assert s["prompt_tokens"] == 20 and s["completion_tokens"] == 10
    assert s["total_tokens"] == 30
    assert s["errors"]["count"] == 0
