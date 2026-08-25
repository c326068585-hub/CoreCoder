"""Tool registry and built-in tool collection.

Built-in tools are registered under their plain names (namespace = implicit).
MCP tools are loaded lazily from the user config and registered under
canonical namespaced names (``<server>__<tool>``).
"""

from .bash import BashTool
from .read import ReadFileTool
from .write import WriteFileTool
from .edit import EditFileTool
from .glob_tool import GlobTool
from .grep import GrepTool
from .agent import AgentTool
from .registry import ToolRegistry

# Built-in tools in the canonical order the model sees them.
ALL_TOOLS = [
    BashTool(),
    ReadFileTool(),
    WriteFileTool(),
    EditFileTool(),
    GlobTool(),
    GrepTool(),
    AgentTool(),
]

# The process-wide registry: built-ins are always present; MCP tools are
# loaded lazily (and exactly once) from the user config on first request.
DEFAULT_REGISTRY = ToolRegistry()
for _tool in ALL_TOOLS:
    DEFAULT_REGISTRY.register(_tool)


def get_tool(name: str):
    """Look up a tool (built-in or MCP) by its registry name.

    Backed by DEFAULT_REGISTRY; built-in lookups behave exactly as before.
    """
    return DEFAULT_REGISTRY.get(name)


def get_all_tools():
    """Return all available tools: built-ins + MCP-discovered ones.

    Backed by DEFAULT_REGISTRY (MCP loads lazily, exactly once). Built-in
    names are unchanged; MCP tools use canonical ``<server>__<tool>`` names.
    """
    DEFAULT_REGISTRY.load_mcp()
    return DEFAULT_REGISTRY.all_tools()
