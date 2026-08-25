"""Real stdio MCP transport tests against the deterministic fixture server.

These tests exercise the actual subprocess/stdin/stdout/JSON-RPC path
(end-to-end through MCPServer), including request-id matching, notification
filtering, malformed JSON, process exit, timeouts, cleanup, and multi-server
isolation. No network and no third-party MCP servers.
"""

import contextlib
import json
import sys
import time
from pathlib import Path

import pytest

from corecoder.agent import Agent
from corecoder.llm import ToolCall
from corecoder.tools import mcp as mcp_module
from corecoder.tools.mcp import (
    MCPProcessError,
    MCPProtocolError,
    MCPTimeoutError,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mcp_fixture_server.py"


@contextlib.contextmanager
def make_server(name="alpha", *flags, timeout=5.0):
    """Start a real fixture server subprocess; always clean up afterwards."""
    server = mcp_module.MCPServer(
        name=name,
        command=sys.executable,
        args=[str(FIXTURE), "--name", name, *flags],
        timeout=timeout,
    )
    try:
        yield server
    finally:
        server.close()


# --- handshake / discovery -------------------------------------------------

def test_initialize_and_tools_list():
    with make_server("alpha", "--tools", "3") as server:
        tools = server.tools()
        assert [t["name"] for t in tools] == [
            "search", "get_user", "create_ticket",
        ]
        for t in tools:
            assert t["description"].startswith("Deterministic fixture tool")
            assert t["inputSchema"]["type"] == "object"


def test_tools_list_respects_explicit_names():
    with make_server("alpha", "--tool-names", "search,get_user") as server:
        assert [t["name"] for t in server.tools()] == ["search", "get_user"]


def test_tools_call_returns_deterministic_text():
    with make_server("alpha", "--tools", "1") as server:
        result = server.call_tool("search", {"query": "abc", "limit": 3})
        assert result == (
            '[fixture:alpha:search] {"limit": 3, "query": "abc"}'
        )


def test_multiple_sequential_tool_calls_keep_ids_straight():
    with make_server("alpha", "--tool-names", "search,get_user") as server:
        first = server.call_tool("search", {"query": "one"})
        second = server.call_tool("get_user", {"id": "42"})
        third = server.call_tool("search", {"query": "two"})
        assert first == '[fixture:alpha:search] {"query": "one"}'
        assert second == '[fixture:alpha:get_user] {"id": "42"}'
        assert third == '[fixture:alpha:search] {"query": "two"}'


# --- notification / malformed / process exit --------------------------------

def test_notification_before_response_is_filtered():
    with make_server("alpha", "--tools", "1",
                     "--notification-before-response") as server:
        result = server.call_tool("search", {"query": "x"})
        assert result == '[fixture:alpha:search] {"query": "x"}'
        assert server.notification_count >= 1


def test_malformed_json_fails_request_not_success():
    with make_server("alpha", "--tools", "1",
                     "--malformed-tools-call-once") as server:
        with pytest.raises(MCPProtocolError):
            server.call_tool("search", {"query": "boom"})
        # Server survives: a second call succeeds.
        result = server.call_tool("search", {"query": "ok"})
        assert result == '[fixture:alpha:search] {"query": "ok"}'


def test_process_exit_wakes_pending_with_error():
    with make_server("alpha", "--tools", "1",
                     "--exit-on-tools-call") as server:
        assert [t["name"] for t in server.tools()] == ["search"]
        with pytest.raises(MCPProcessError):
            server.call_tool("search", {"query": "x"})


# --- timeout ----------------------------------------------------------------

def test_request_timeout_raises_typed_error():
    with make_server("alpha", "--tools", "1",
                     "--sleep-on-tool-call", "0.6", timeout=0.2) as server:
        started = time.monotonic()
        with pytest.raises(MCPTimeoutError):
            server.call_tool("search", {"query": "slow"})
        assert time.monotonic() - started < 3.0  # really returns, no hang


def test_timeout_does_not_block_agent():
    with make_server("alpha", "--tools", "1",
                     "--sleep-on-tool-call", "0.6", timeout=0.2) as server:
        tool = mcp_module.MCPTool(server, {"name": "search", "description": "d",
                                           "inputSchema": {"type": "object",
                                                           "properties": {}}})
        agent = Agent(llm=object(), tools=[tool])
        started = time.monotonic()
        result = agent._exec_tool(ToolCall("c1", "alpha__search", {"query": "slow"}))
        elapsed = time.monotonic() - started
        assert "timed out" in result
        assert elapsed < 3.0


# --- lifecycle / isolation ---------------------------------------------------

def test_close_terminates_process_and_is_idempotent():
    server = mcp_module.MCPServer(
        name="alpha", command=sys.executable,
        args=[str(FIXTURE), "--name", "alpha", "--tools", "1"],
        timeout=5.0,
    )
    assert server.tools()
    server.close()
    assert server._proc.poll() is not None  # no zombie
    assert not server._reader_thread.is_alive()
    server.close()  # idempotent
    assert server._proc.poll() is not None


def test_two_servers_are_isolated():
    with make_server("alpha", "--tool-names", "search") as a, \
            make_server("beta", "--tool-names", "get_user") as b:
        assert [t["name"] for t in a.tools()] == ["search"]
        assert [t["name"] for t in b.tools()] == ["get_user"]
        assert a.call_tool("search", {"query": "a"}) == (
            '[fixture:alpha:search] {"query": "a"}'
        )
        assert b.call_tool("get_user", {"id": "7"}) == (
            '[fixture:beta:get_user] {"id": "7"}'
        )


def test_two_servers_same_remote_name_coexist(tmp_path):
    config = {
        "mcpServers": {
            "github": {
                "command": sys.executable,
                "args": [str(FIXTURE), "--name", "github", "--tool-names", "search"],
            },
            "jira": {
                "command": sys.executable,
                "args": [str(FIXTURE), "--name", "jira", "--tool-names", "search"],
            },
        }
    }
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(config))

    tools = {t.name: t for t in mcp_module.load_mcp_tools(path)}
    try:
        assert set(tools) == {"github__search", "jira__search"}
        assert tools["github__search"].server_name == "github"
        assert tools["github__search"].remote_name == "search"
        assert tools["jira__search"].server_name == "jira"
        assert tools["github__search"].execute(query="g") == (
            '[fixture:github:search] {"query": "g"}'
        )
        assert tools["jira__search"].execute(query="j") == (
            '[fixture:jira:search] {"query": "j"}'
        )
    finally:
        for tool in tools.values():
            tool._server.close()


def test_stderr_noise_does_not_break_protocol():
    with make_server("alpha", "--tools", "2", "--stderr-noise") as server:
        assert [t["name"] for t in server.tools()] == ["search", "get_user"]
        result = server.call_tool("search", {"query": "x"})
        assert result == '[fixture:alpha:search] {"query": "x"}'
