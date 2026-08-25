"""Tests for ToolRegistry, MCP canonical naming, and active-tools plumbing."""

import json

from corecoder.agent import Agent
from corecoder.tools import (
    ALL_TOOLS,
    DEFAULT_REGISTRY,
    ToolRegistry,
    get_all_tools,
    get_tool,
)
from corecoder.tools.base import ConcurrencyMode
from corecoder.tools.mcp import MCPTool, _sanitize_name, load_mcp_tools
from corecoder.tools import mcp as mcp_module


class RecordingServer:
    """Fake MCPServer that records tools/call invocations."""

    def __init__(self, name, command, args, env=None, timeout=None):
        self.name = name
        self.calls = []

    def tools(self):
        return [
            {"name": "search", "description": "Search things",
             "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
            {"name": "get_user", "description": "Get a user",
             "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
        ]

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return f"ok:{name}"


def make_mcp_tool(server_name="alpha", remote_name="search"):
    server = RecordingServer(server_name, "fake", [])
    tool = MCPTool(server, {"name": remote_name, "description": "d",
                            "inputSchema": {"type": "object", "properties": {}}})
    return tool


# --- naming ----------------------------------------------------------------

def test_builtin_names_unchanged():
    assert [t.name for t in ALL_TOOLS] == [
        "bash", "read_file", "write_file", "edit_file", "glob", "grep", "agent",
    ]
    assert [t.name for t in DEFAULT_REGISTRY.builtins()] == [t.name for t in ALL_TOOLS]


def test_mcp_canonical_namespace():
    tool = make_mcp_tool(server_name="jira", remote_name="search")
    assert tool.server_name == "jira"
    assert tool.remote_name == "search"
    assert tool.canonical_name == "jira__search"
    assert tool.name == "jira__search"  # LLM schema name


def test_sanitize_server_name():
    assert _sanitize_name("my server") == "my_server"
    assert _sanitize_name("a/b:c") == "a_b_c"
    assert _sanitize_name("already-good_1") == "already-good_1"
    assert _sanitize_name("!!!") == "server"  # empty -> deterministic fallback


def test_two_servers_same_remote_name_coexist():
    registry = ToolRegistry()
    assert registry.register_mcp(make_mcp_tool("github", "search"))
    assert registry.register_mcp(make_mcp_tool("jira", "search"))
    assert registry.get("github__search") is not None
    assert registry.get("jira__search") is not None
    assert len(registry.mcp_tools()) == 2


# --- canonical -> remote mapping -------------------------------------------

def test_canonical_to_remote_call_mapping():
    server = RecordingServer("jira", "fake", [])
    tool = MCPTool(server, {"name": "search", "description": "d",
                            "inputSchema": {"type": "object", "properties": {}}})
    tool.execute(q="x")
    # tools/call must receive the REMOTE name, never the canonical name.
    assert server.calls == [("search", {"q": "x"})]


# --- duplicate semantics ----------------------------------------------------

def test_same_server_duplicate_tool_skipped_with_warning(tmp_path, monkeypatch, capsys):
    class DupServer:
        def __init__(self, name, command, args, env=None, timeout=None):
            self.name = name

        def tools(self):
            return [
                {"name": "dup", "description": "first",
                 "inputSchema": {"type": "object", "properties": {}}},
                {"name": "dup", "description": "second",
                 "inputSchema": {"type": "object", "properties": {}}},
            ]

    monkeypatch.setattr(mcp_module, "MCPServer", DupServer)
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"alpha": {"command": "fake"}}}))
    tools = load_mcp_tools(path)
    warning = capsys.readouterr().err

    assert len(tools) == 1
    assert tools[0].description == "first"  # deterministic first-wins
    assert "defines tool 'dup' twice" in warning


def test_registry_register_duplicate_builtin_raises():
    registry = ToolRegistry()
    registry.register(get_tool("bash"))
    try:
        registry.register(get_tool("bash"))
    except ValueError as e:
        assert "already registered" in str(e)
    else:
        raise AssertionError("duplicate builtin registration must raise")


# --- registry lookup / ordering ---------------------------------------------

def test_registry_get():
    registry = ToolRegistry()
    for tool in ALL_TOOLS:
        registry.register(tool)
    registry.register_mcp(make_mcp_tool("alpha", "search"))
    assert registry.get("bash") is not None
    assert registry.get("alpha__search") is not None
    assert registry.get("missing") is None


def test_registry_all_tools_deterministic_order():
    registry = ToolRegistry()
    for tool in ALL_TOOLS:
        registry.register(tool)
    registry.register_mcp(make_mcp_tool("alpha", "search"))
    registry.register_mcp(make_mcp_tool("beta", "create_ticket"))

    first = [t.name for t in registry.all_tools()]
    second = [t.name for t in registry.all_tools()]

    assert first == second
    assert first[:7] == [t.name for t in ALL_TOOLS]  # builtins first
    assert first[7:] == ["alpha__search", "beta__create_ticket"]  # mcp in reg order


def test_get_all_tools_compatibility():
    tools = get_all_tools()
    # Built-ins keep their original names and leading order; MCP (if any)
    # appends after them with canonical names.
    assert [t.name for t in tools[:7]] == [t.name for t in ALL_TOOLS]
    assert get_tool("bash").name == "bash"
    assert get_tool("read_file").name == "read_file"


# --- active tool plumbing ----------------------------------------------------

def _mixed_agent(registry):
    return Agent(
        llm=object(),
        tools=registry.all_tools(),
    )


def test_system_prompt_inventory_matches_active_tools():
    registry = ToolRegistry()
    for tool in ALL_TOOLS:
        registry.register(tool)
    registry.register_mcp(make_mcp_tool("jira", "search"))
    agent = _mixed_agent(registry)

    assert [t.name for t in agent.active_tools] == [t.name for t in registry.all_tools()]
    for tool in agent.active_tools:
        assert f"**{tool.name}**" in agent._system


def test_llm_schemas_match_active_collection():
    registry = ToolRegistry()
    for tool in ALL_TOOLS:
        registry.register(tool)
    registry.register_mcp(make_mcp_tool("jira", "search"))
    agent = _mixed_agent(registry)

    schema_names = [s["function"]["name"] for s in agent._tool_schemas()]
    assert schema_names == [t.name for t in agent.active_tools]
    assert "jira__search" in schema_names
    assert "bash" in schema_names
