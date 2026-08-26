"""Tests for MCP resource metadata scheduling (Phase 3E).

MCP tools stay EXCLUSIVE by default; resource metadata only refines the
scheduler when a non-exclusive mode is configured AND every declared
resource resolves cleanly for the call. Missing/malformed metadata always
falls back to EXCLUSIVE.
"""

import pytest

from corecoder.agent import Agent
from corecoder.llm import ToolCall
from corecoder.tools.base import ConcurrencyMode
from corecoder.tools.context import ToolContext
from corecoder.tools.mcp import MCPTool

import tempfile


class FakeServer:
    def __init__(self, name):
        self.name = name

    def call_tool(self, name, arguments):
        return "ok"


def mcp_tool(server, name, mode, resource_config=None):
    return MCPTool(
        FakeServer(server),
        {"name": name, "description": f"{name} tool",
         "inputSchema": {"type": "object",
                         "properties": {"path": {"type": "string"},
                                        "doc": {"type": "string"}}}},
        concurrency_mode=mode,
        resource_config=resource_config,
    )


FS_READ = {"reads": [{"namespace": "filesystem", "argument": "path"}]}
FS_WRITE = {"writes": [{"namespace": "filesystem", "argument": "path"}]}
FS_READWRITE = {"reads": [{"namespace": "filesystem", "argument": "path"}],
                "writes": [{"namespace": "filesystem", "argument": "path"}]}


def make_agent(tools):
    ws = tempfile.mkdtemp()
    return Agent(llm=object(), tools=tools, tool_context=ToolContext(ws))


def call(name, arguments):
    return ToolCall("c", name, arguments)


def test_read_read_same_resource_parallel():
    a = mcp_tool("docs", "read_doc", ConcurrencyMode.READ_ONLY, FS_READ)
    b = mcp_tool("docs", "read_other", ConcurrencyMode.READ_ONLY, FS_READ)
    agent = make_agent([a, b])
    assert not agent._calls_conflict(
        call("docs__read_doc", {"path": "x.md"}),
        call("docs__read_other", {"path": "x.md"}),
    )


def test_read_write_same_resource_conflicts():
    r = mcp_tool("docs", "read_doc", ConcurrencyMode.READ_ONLY, FS_READ)
    w = mcp_tool("docs", "update_doc", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    agent = make_agent([r, w])
    assert agent._calls_conflict(
        call("docs__read_doc", {"path": "x.md"}),
        call("docs__update_doc", {"path": "x.md"}),
    )


def test_write_write_same_resource_conflicts():
    w1 = mcp_tool("docs", "upd_a", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    w2 = mcp_tool("docs", "upd_b", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    agent = make_agent([w1, w2])
    assert agent._calls_conflict(
        call("docs__upd_a", {"path": "x.md"}),
        call("docs__upd_b", {"path": "x.md"}),
    )


def test_write_write_different_resources_parallel():
    w1 = mcp_tool("docs", "upd_a", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    w2 = mcp_tool("docs", "upd_b", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    agent = make_agent([w1, w2])
    assert not agent._calls_conflict(
        call("docs__upd_a", {"path": "a.md"}),
        call("docs__upd_b", {"path": "b.md"}),
    )


def test_missing_argument_falls_back_exclusive():
    w = mcp_tool("docs", "upd", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    r = mcp_tool("docs", "read", ConcurrencyMode.READ_ONLY, FS_READ)
    agent = make_agent([w, r])
    # upd without the path argument cannot resolve its resource -> EXCLUSIVE
    assert agent._calls_conflict(
        call("docs__upd", {}),
        call("docs__read", {"path": "a.md"}),
    )


def test_malformed_metadata_falls_back_exclusive():
    bad = {"writes": [{"namespace": "filesystem"}]}  # no "argument"
    w = mcp_tool("docs", "upd", ConcurrencyMode.RESOURCE_WRITE, bad)
    r = mcp_tool("docs", "read", ConcurrencyMode.READ_ONLY, FS_READ)
    agent = make_agent([w, r])
    assert agent._calls_conflict(
        call("docs__upd", {"path": "a.md"}),
        call("docs__read", {"path": "a.md"}),
    )


def test_unconfigured_mcp_stays_exclusive():
    a = mcp_tool("docs", "read_doc", ConcurrencyMode.READ_ONLY)  # no resources
    b = mcp_tool("docs", "read_other", ConcurrencyMode.READ_ONLY)
    agent = make_agent([a, b])
    # explicit read_only mode with no resource metadata: parallel is allowed
    # (operator explicitly opted in), matching pre-existing behavior
    assert not agent._calls_conflict(
        call("docs__read_doc", {"path": "x.md"}),
        call("docs__read_other", {"path": "y.md"}),
    )
    # default EXCLUSIVE MCP (no mode configured) conflicts with everything
    e1 = mcp_tool("docs", "mystery", ConcurrencyMode.EXCLUSIVE)
    e2 = mcp_tool("docs", "mystery2", ConcurrencyMode.EXCLUSIVE)
    agent2 = make_agent([e1, e2])
    assert agent2._calls_conflict(
        call("docs__mystery", {}),
        call("docs__mystery2", {}),
    )


def test_cross_server_different_resources_parallel():
    a = mcp_tool("github", "write", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    b = mcp_tool("jira", "write", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    agent = make_agent([a, b])
    assert not agent._calls_conflict(
        call("github__write", {"path": "a.md"}),
        call("jira__write", {"path": "b.md"}),
    )


def test_execution_batches_respect_resources():
    r = mcp_tool("docs", "read", ConcurrencyMode.READ_ONLY, FS_READ)
    w = mcp_tool("docs", "write", ConcurrencyMode.RESOURCE_WRITE, FS_WRITE)
    agent = make_agent([r, w])
    calls = [
        call("docs__read", {"path": "x.md"}),
        call("docs__write", {"path": "x.md"}),
        call("docs__read", {"path": "x.md"}),
    ]
    batches = agent._build_execution_batches(calls)
    # read -> write (conflict barrier) -> read: three separate batches; the
    # write batch carries the conflict barrier so later reads wait for it
    assert [len(b.calls) for b in batches] == [1, 1, 1]
    assert [b.conflict_barrier for b in batches] == [False, True, True]
