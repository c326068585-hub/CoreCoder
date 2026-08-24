"""Tool registry."""

from .bash import BashTool
from .read import ReadFileTool
from .write import WriteFileTool
from .edit import EditFileTool
from .glob_tool import GlobTool
from .grep import GrepTool
from .agent import AgentTool

ALL_TOOLS = [
    BashTool(),
    ReadFileTool(),
    WriteFileTool(),
    EditFileTool(),
    GlobTool(),
    GrepTool(),
    AgentTool(),
]


def get_tool(name: str):
    """Look up a built-in tool by name."""
    for t in ALL_TOOLS:
        if t.name == name:
            return t
    return None


def get_all_tools():
    """Return all available tools, including MCP-discovered ones.

    ALL_TOOLS is kept stable (7 built-in tools) so existing tests pass
    unchanged. MCP tools are loaded on demand when the agent starts.
    """
    tools = list(ALL_TOOLS)
    try:
        from .mcp import load_mcp_tools
        mcp_tools = load_mcp_tools()
        tools.extend(mcp_tools)
    except Exception as e:
        import sys
        print(f"[MCP] Warning: {e}", file=sys.stderr)
    return tools
