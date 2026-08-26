"""Tests for the per-agent executor lifecycle (Phase 3E).

One ThreadPoolExecutor per Agent, created lazily and reused across batches;
batch dependency barriers are preserved (a later batch never starts before
an earlier one finishes); close() shuts it down; sub-agents own their own.
"""

import threading
import time

from corecoder.agent import Agent
from corecoder.llm import ToolCall
from corecoder.tools.base import ConcurrencyMode, Tool


class RecordingTool(Tool):
    description = "test"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, name, mode, events, delay=0.0, fail=False):
        self.name = name
        self.concurrency_mode = mode
        self.events = events
        self.delay = delay
        self.fail = fail

    def execute(self, **kwargs):
        self.events.append(("start", self.name, time.monotonic(), threading.get_ident()))
        time.sleep(self.delay)
        self.events.append(("end", self.name, time.monotonic(), threading.get_ident()))
        if self.fail:
            raise RuntimeError("boom")
        return self.name


def call(index, name, args=None):
    return ToolCall(f"call-{index}", name, args or {})


def test_single_executor_reused_across_batches():
    events = []
    tools = [
        RecordingTool("read-a", ConcurrencyMode.READ_ONLY, events, 0.02),
        RecordingTool("read-b", ConcurrencyMode.READ_ONLY, events, 0.02),
        RecordingTool("write", ConcurrencyMode.EXCLUSIVE, events, 0.01),
        RecordingTool("read-c", ConcurrencyMode.READ_ONLY, events, 0.02),
    ]
    agent = Agent(llm=object(), tools=tools)
    agent._exec_tools_safely([
        call(0, "read-a"),
        call(1, "read-b"),
        call(2, "write"),
        call(3, "read-c"),
    ])
    # two parallel batches -> the SAME executor instance is reused
    assert agent._executor is not None
    first = agent._executor
    agent._exec_tools_safely([call(0, "read-a"), call(1, "read-b")])
    assert agent._executor is first
    assert agent._executor_created is True


def test_conflicting_batches_still_serial():
    events = []
    tools = [
        RecordingTool("read", ConcurrencyMode.READ_ONLY, events, 0.02),
        RecordingTool("write", ConcurrencyMode.EXCLUSIVE, events, 0.02),
        RecordingTool("read2", ConcurrencyMode.READ_ONLY, events, 0.02),
    ]
    agent = Agent(llm=object(), tools=tools)
    results = agent._exec_tools_safely([
        call(0, "read"), call(1, "write"), call(2, "read2"),
    ])
    times = {(event, name): ts for event, name, ts, _ in events}
    assert results == ["read", "write", "read2"]
    assert times[("end", "read")] <= times[("start", "write")]
    assert times[("end", "write")] <= times[("start", "read2")]


def test_same_batch_still_parallel():
    events = []
    tools = [
        RecordingTool("a", ConcurrencyMode.READ_ONLY, events, 0.08),
        RecordingTool("b", ConcurrencyMode.READ_ONLY, events, 0.08),
    ]
    agent = Agent(llm=object(), tools=tools)
    agent._exec_tools_safely([call(0, "a"), call(1, "b")])
    starts = {name: ts for event, name, ts, _ in events if event == "start"}
    ends = {name: ts for event, name, ts, _ in events if event == "end"}
    assert starts["a"] < ends["b"]
    assert starts["b"] < ends["a"]


def test_result_ordering_unchanged():
    events = []
    tools = [
        RecordingTool("slow", ConcurrencyMode.READ_ONLY, events, 0.06),
        RecordingTool("fast", ConcurrencyMode.READ_ONLY, events, 0.01),
    ]
    agent = Agent(llm=object(), tools=tools)
    results = agent._exec_tools_safely([call(0, "slow"), call(1, "fast")])
    assert results == ["slow", "fast"]


def test_close_shuts_down_executor():
    events = []
    tools = [RecordingTool("a", ConcurrencyMode.READ_ONLY, events, 0.01),
             RecordingTool("b", ConcurrencyMode.READ_ONLY, events, 0.01)]
    agent = Agent(llm=object(), tools=tools)
    agent._exec_tools_safely([call(0, "a"), call(1, "b")])
    assert agent._executor is not None
    agent.close()
    assert agent._executor is None
    assert agent._executor_created is False
    agent.close()  # idempotent


def test_chat_finally_closes_executor():
    class DoneLLM:
        trace = None

        def chat(self, messages, tools=None, on_token=None, trace_round=None,
                 purpose=None):
            from corecoder.llm import LLMResponse
            return LLMResponse(content="done")

    events = []
    tools = [RecordingTool("a", ConcurrencyMode.READ_ONLY, events, 0.01),
             RecordingTool("b", ConcurrencyMode.READ_ONLY, events, 0.01)]
    agent = Agent(llm=DoneLLM(), tools=tools)
    agent._exec_tools_safely([call(0, "a"), call(1, "b")])
    assert agent._executor is not None
    agent.chat("hi")  # chat's finally must shut the executor down
    assert agent._executor is None


def test_exception_does_not_leak_workers():
    events = []
    tools = [
        RecordingTool("ok-a", ConcurrencyMode.READ_ONLY, events, 0.01),
        RecordingTool("broken", ConcurrencyMode.READ_ONLY, events, 0.0, fail=True),
        RecordingTool("ok-b", ConcurrencyMode.READ_ONLY, events, 0.01),
    ]
    agent = Agent(llm=object(), tools=tools)
    results = agent._exec_tools_safely([
        call(0, "ok-a"), call(1, "broken"), call(2, "ok-b"),
    ])
    assert results[0] == "ok-a"
    assert results[1].startswith("Error executing broken:")
    assert results[2] == "ok-b"
    # a later batch still works on the same executor
    later = agent._exec_tools_safely([call(0, "ok-a"), call(1, "ok-b")])
    assert later == ["ok-a", "ok-b"]


def test_subagent_executor_ownership_independent():
    events = []
    tools = [RecordingTool("a", ConcurrencyMode.READ_ONLY, events, 0.01),
             RecordingTool("b", ConcurrencyMode.READ_ONLY, events, 0.01)]
    parent = Agent(llm=object(), tools=tools)
    parent._exec_tools_safely([call(0, "a"), call(1, "b")])
    child = Agent(llm=object(), tools=tools)
    child._exec_tools_safely([call(0, "a"), call(1, "b")])
    assert parent._executor is not None
    assert child._executor is not None
    assert parent._executor is not child._executor
    parent.close()
    assert parent._executor is None
    assert child._executor is not None  # child unaffected
    child.close()
