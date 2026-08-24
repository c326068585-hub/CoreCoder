"""Tests for parameter-sensitive read-only sub-agent concurrency."""

import time
import re

from corecoder.agent import Agent
from corecoder.approval import ApprovalRequired
from corecoder.llm import ToolCall
from corecoder.tools.agent import AgentTool
from corecoder.tools.base import ConcurrencyMode
from corecoder.tools.context import ToolContext
from corecoder.tools.grep import GrepTool
from corecoder.tools.read import ReadFileTool
from corecoder.tools.write import WriteFileTool
import pytest


class DummyLLM:
    def __init__(self):
        self.total_prompt_tokens = 10
        self.total_completion_tokens = 5


class BrokenModeAgentTool(AgentTool):
    def concurrency_mode_for(self, arguments):
        raise RuntimeError("broken metadata")


def agent_call(index, mode):
    return ToolCall(
        id=f"agent-{index}",
        name="agent",
        arguments={"task": f"task {index}", "mode": mode},
    )


def make_parent():
    agent_tool = AgentTool()
    parent = Agent(
        llm=DummyLLM(),
        tools=[ReadFileTool(), GrepTool(), WriteFileTool(), agent_tool],
    )
    return parent, agent_tool


def test_agent_mode_controls_concurrency_per_call():
    _, tool = make_parent()

    assert tool.concurrency_mode_for({"mode": "read_only"}) == ConcurrencyMode.READ_ONLY
    assert tool.concurrency_mode_for({"mode": "standard"}) == ConcurrencyMode.EXCLUSIVE
    assert tool.concurrency_mode_for({"mode": "isolated_write"}) == ConcurrencyMode.RESOURCE_WRITE
    assert tool.concurrency_mode_for({}) == ConcurrencyMode.EXCLUSIVE


def test_two_read_only_agent_calls_form_parallel_batch():
    parent, _ = make_parent()

    batches = parent._build_execution_batches([
        agent_call(0, "read_only"),
        agent_call(1, "read_only"),
    ])

    assert len(batches) == 1
    assert batches[0].parallel is True
    assert len(batches[0].calls) == 2


def test_standard_agent_calls_remain_serial():
    parent, _ = make_parent()

    batches = parent._build_execution_batches([
        agent_call(0, "standard"),
        agent_call(1, "standard"),
    ])

    assert [(batch.parallel, len(batch.calls)) for batch in batches] == [
        (False, 1),
        (False, 1),
    ]


def test_isolated_write_agent_calls_form_parallel_batch():
    parent, _ = make_parent()

    batches = parent._build_execution_batches([
        agent_call(0, "isolated_write"),
        agent_call(1, "isolated_write"),
    ])

    assert len(batches) == 1
    assert batches[0].parallel is True
    assert len(batches[0].calls) == 2


def test_isolated_write_returns_patch_without_touching_parent(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    target = source / "value.txt"
    target.write_text("before\n")
    agent_tool = AgentTool()
    parent = Agent(
        llm=DummyLLM(),
        tools=[ReadFileTool(), WriteFileTool(), agent_tool],
        tool_context=ToolContext(source),
    )

    def fake_chat(self, task, **kwargs):
        write = next(tool for tool in self.tools if tool.name == "write_file")
        write.execute("value.txt", "after\n")
        return "done"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = agent_tool.execute("change value", mode="isolated_write")

    assert target.read_text() == "before\n"
    assert "Sub-agent completed: isolated_write" in result
    assert "-before" in result
    assert "+after" in result

    patch_id = re.search(r"Pending patch: ([0-9a-f]+)", result).group(1)
    applied = agent_tool.execute(action="apply_patch", patch_id=patch_id, approved=True)
    assert applied.startswith("Applied 1 file change(s)")
    assert target.read_text() == "after\n"
    assert agent_tool.execute(action="list_patches") == "No pending patches."


def test_isolated_patch_rejects_changed_base(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    target = source / "value.txt"
    target.write_text("base\n")
    agent_tool = AgentTool()
    Agent(
        llm=DummyLLM(),
        tools=[WriteFileTool(), agent_tool],
        tool_context=ToolContext(source),
    )

    def fake_chat(self, task, **kwargs):
        next(tool for tool in self.tools if tool.name == "write_file").execute(
            "value.txt", "agent\n"
        )
        return "done"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = agent_tool.execute("change", mode="isolated_write")
    patch_id = re.search(r"Pending patch: ([0-9a-f]+)", result).group(1)
    target.write_text("external\n")

    conflict = agent_tool.execute(action="apply_patch", patch_id=patch_id, approved=True)
    assert conflict.startswith("Patch conflict")
    assert target.read_text() == "external\n"
    assert patch_id in agent_tool.execute(action="list_patches")
    assert agent_tool.execute(action="discard_patch", patch_id=patch_id).startswith("Discarded")


def test_isolated_patch_requires_explicit_approval(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "value.txt").write_text("base\n")
    agent_tool = AgentTool()
    Agent(
        llm=DummyLLM(),
        tools=[WriteFileTool(), agent_tool],
        tool_context=ToolContext(source),
    )

    def fake_chat(self, task, **kwargs):
        next(tool for tool in self.tools if tool.name == "write_file").execute(
            "value.txt", "agent\n"
        )
        return "done"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = agent_tool.execute("change", mode="isolated_write")
    patch_id = re.search(r"Pending patch: ([0-9a-f]+)", result).group(1)

    with pytest.raises(ApprovalRequired) as exc:
        agent_tool.execute(action="apply_patch", patch_id=patch_id)

    assert exc.value.request.risk_level == "medium"
    assert patch_id in exc.value.request.command
    assert (source / "value.txt").read_text() == "base\n"


def test_read_only_subagents_execute_concurrently(monkeypatch):
    parent, _ = make_parent()
    events = []

    def fake_chat(self, task, **kwargs):
        events.append(("start", task, time.monotonic()))
        time.sleep(0.08)
        events.append(("end", task, time.monotonic()))
        return "analysis"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    results = parent._exec_tools_safely([
        agent_call(0, "read_only"),
        agent_call(1, "read_only"),
    ])

    starts = [timestamp for event, _, timestamp in events if event == "start"]
    ends = [timestamp for event, _, timestamp in events if event == "end"]
    assert len(starts) == 2
    assert max(starts) < min(ends)
    assert all("Sub-agent completed: read_only" in result for result in results)


def test_read_only_subagent_receives_only_read_tools(monkeypatch):
    parent, agent_tool = make_parent()
    observed = {}

    def fake_chat(self, task, **kwargs):
        observed["tools"] = [tool.name for tool in self.tools]
        observed["task"] = task
        observed["llm"] = self.llm
        return "analysis"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = agent_tool.execute("inspect code", mode="read_only")

    assert observed["tools"] == ["read_file", "grep"]
    assert "Read-only sub-agent" in observed["task"]
    assert observed["llm"] is not parent.llm
    assert observed["llm"].total_prompt_tokens == 0
    assert "Sub-agent completed: read_only" in result


def test_invalid_agent_mode_is_rejected():
    _, agent_tool = make_parent()
    assert agent_tool.execute("task", mode="write") == "Error: invalid agent mode 'write'"


def test_broken_dynamic_mode_falls_back_to_exclusive():
    tool = BrokenModeAgentTool()
    parent = Agent(llm=DummyLLM(), tools=[tool])

    batches = parent._build_execution_batches([
        agent_call(0, "read_only"),
        agent_call(1, "read_only"),
    ])

    assert [(batch.parallel, len(batch.calls)) for batch in batches] == [
        (False, 1),
        (False, 1),
    ]
