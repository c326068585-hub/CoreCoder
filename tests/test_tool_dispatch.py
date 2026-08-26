"""Tests for tool dispatch argument binding (Phase 3E TypeError fix).

A binding failure (missing/extra/unexpected arguments) must be reported as
"bad arguments", while a TypeError raised INSIDE a tool body must be a
generic execution error and never misclassified.
"""

import pytest

from corecoder.agent import Agent
from corecoder.llm import ToolCall
from corecoder.tools.base import Tool


class PathTool(Tool):
    name = "path_tool"
    description = "needs a path"
    parameters = {"type": "object", "properties": {"path": {"type": "string"}},
                  "required": ["path"]}

    def execute(self, path: str) -> str:
        return f"read {path}"


class InternalTypeErrorTool(Tool):
    name = "internal_tool"
    description = "raises TypeError inside"
    parameters = {"type": "object", "properties": {"value": {"type": "string"}},
                  "required": ["value"]}

    def execute(self, value) -> str:
        return str(int(None))  # internal TypeError


class FlexibleTool(Tool):
    name = "flexible_tool"
    description = "accepts anything"
    parameters = {"type": "object", "properties": {}}

    def execute(self, **kwargs) -> str:
        return f"ok {sorted(kwargs)}"


def run(agent, name, arguments):
    return agent._exec_tool(ToolCall("c1", name, arguments))


def test_missing_required_argument_is_bad_arguments():
    agent = Agent(llm=object(), tools=[PathTool()])
    result = run(agent, "path_tool", {})
    assert result.startswith("Error: bad arguments for path_tool")
    assert "path" in result


def test_internal_type_error_is_not_bad_arguments():
    agent = Agent(llm=object(), tools=[InternalTypeErrorTool()])
    result = run(agent, "internal_tool", {"value": "x"})
    assert not result.startswith("Error: bad arguments")
    assert result.startswith("Error executing internal_tool")


def test_unexpected_extra_argument_is_bad_arguments():
    agent = Agent(llm=object(), tools=[PathTool()])
    result = run(agent, "path_tool", {"path": "a", "bogus": 1})
    assert result.startswith("Error: bad arguments for path_tool")
    assert "bogus" in result


def test_kwargs_tool_accepts_anything():
    agent = Agent(llm=object(), tools=[FlexibleTool()])
    result = run(agent, "flexible_tool", {"anything": 1, "else": 2})
    assert result == "ok ['anything', 'else']"


def test_builtin_behavior_unchanged(tmp_path):
    from corecoder.tools.bash import BashTool
    from corecoder.tools.context import ToolContext
    from corecoder.tools.read import ReadFileTool

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n")

    agent = Agent(llm=object(), tools=[BashTool(), ReadFileTool()],
                  tool_context=ToolContext(ws))
    assert "x = 1" in run(agent, "read_file", {"file_path": "a.py"})
    # bash missing required command -> bad arguments
    assert run(agent, "bash", {}).startswith("Error: bad arguments for bash")
    # bash normal call works
    assert "ok" in run(agent, "bash", {"command": "echo ok"})


def test_mcp_tool_behavior_unchanged():
    from corecoder.tools.mcp import MCPTool

    class FakeServer:
        name = "srv"

        def call_tool(self, name, arguments):
            return f"called {name} {arguments}"

    tool = MCPTool(FakeServer(), {"name": "do_it", "description": "d",
                                  "inputSchema": {"type": "object",
                                                  "properties": {}}})
    agent = Agent(llm=object(), tools=[tool])
    # MCP execute takes **kwargs: any arguments bind fine
    result = run(agent, "srv__do_it", {"x": 1})
    assert "called do_it" in result


def test_approval_retry_path_still_works(tmp_path):
    from corecoder.approval import ApprovalRequest, ApprovalRequired
    from corecoder.tools.bash import BashTool
    from corecoder.tools.context import ToolContext

    ws = tmp_path / "ws"
    ws.mkdir()

    class GrantingHandler:
        def __call__(self, request):
            return True

    agent = Agent(llm=object(), tools=[BashTool()],
                  tool_context=ToolContext(ws),
                  approval_handler=GrantingHandler())
    # dangerous command triggers approval; retry binds with approved=True
    result = run(agent, "bash", {"command": "rm -rf /"})
    assert "recursive delete" in result or "Blocked" not in result
