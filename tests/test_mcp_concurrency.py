"""Tests for explicit MCP tool concurrency configuration."""

import json

from corecoder.tools import mcp as mcp_module
from corecoder.tools.base import ConcurrencyMode


class FakeMCPServer:
    tool_defs = [
        {
            "name": "search_documents",
            "description": "Search without mutation",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "update_document",
            "description": "Update a document",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]

    def __init__(self, name, command, args, env=None, timeout=None):
        self.name = name

    def tools(self):
        return list(self.tool_defs)

    def call_tool(self, name, arguments):
        return name


def write_config(tmp_path, server_config):
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"docs": server_config}}))
    return path


def test_mcp_tools_default_to_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_module, "MCPServer", FakeMCPServer)
    path = write_config(tmp_path, {"command": "fake"})

    tools = mcp_module.load_mcp_tools(path)

    assert all(tool.concurrency_mode == ConcurrencyMode.EXCLUSIVE for tool in tools)


def test_mcp_read_only_tool_can_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_module, "MCPServer", FakeMCPServer)
    path = write_config(tmp_path, {
        "command": "fake",
        "tool_concurrency": {
            "search_documents": "read_only",
            "update_document": "exclusive",
        },
    })

    tools = {tool.name: tool for tool in mcp_module.load_mcp_tools(path)}

    assert tools["docs__search_documents"].concurrency_mode == ConcurrencyMode.READ_ONLY
    assert tools["docs__update_document"].concurrency_mode == ConcurrencyMode.EXCLUSIVE


def test_invalid_mcp_concurrency_mode_warns_and_falls_back(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(mcp_module, "MCPServer", FakeMCPServer)
    path = write_config(tmp_path, {
        "command": "fake",
        "tool_concurrency": {"search_documents": "parallel"},
    })

    tools = {tool.name: tool for tool in mcp_module.load_mcp_tools(path)}
    warning = capsys.readouterr().err

    assert tools["docs__search_documents"].concurrency_mode == ConcurrencyMode.EXCLUSIVE
    assert "invalid concurrency mode 'parallel'" in warning


def test_non_object_mcp_concurrency_config_falls_back(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(mcp_module, "MCPServer", FakeMCPServer)
    path = write_config(tmp_path, {
        "command": "fake",
        "tool_concurrency": ["search_documents"],
    })

    tools = mcp_module.load_mcp_tools(path)
    warning = capsys.readouterr().err

    assert all(tool.concurrency_mode == ConcurrencyMode.EXCLUSIVE for tool in tools)
    assert "tool_concurrency must be an object" in warning
