"""Tool registry: deterministic collection of built-in and MCP tools.

The registry is the single place tools are registered and looked up.
Built-in tools use their plain names (``bash``, ``read_file``, ...); MCP
tools use canonical namespaced names (``<server>__<tool>``) so tools with
the same remote name from different servers can coexist.

Registration order is preserved: ``all_tools()`` returns built-ins (in
registration order) followed by MCP tools (in server-config / tools-list
order), so schema ordering is deterministic across runs.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .base import Tool


class ToolRegistry:
    """Holds built-in and MCP tools with deterministic ordering and lookup."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._builtin_names: list[str] = []
        self._mcp_names: list[str] = []
        self._mcp_loaded = False

    # -- registration ---------------------------------------------------

    def register(self, tool: Tool) -> Tool:
        """Register a built-in tool under its own (unprefixed) name."""
        if tool.name in self._tools:
            raise ValueError(f"tool '{tool.name}' already registered")
        self._tools[tool.name] = tool
        self._builtin_names.append(tool.name)
        return tool

    def register_mcp(self, tool: Tool) -> bool:
        """Register an MCP tool under its canonical (namespaced) name.

        Returns False and leaves the registry unchanged when the canonical
        name is already taken — deterministic first-wins, never silent.
        """
        if tool.name in self._tools:
            return False
        self._tools[tool.name] = tool
        self._mcp_names.append(tool.name)
        return True

    def load_mcp(self, loader: Callable[[], list[Tool]] | None = None) -> None:
        """Load and register MCP tools exactly once (lazy).

        ``loader`` defaults to ``corecoder.tools.mcp.load_mcp_tools`` with the
        user config path. Failures are reported on stderr and never crash the
        registry; a second call is a no-op (load-once semantics).
        """
        if self._mcp_loaded:
            return
        self._mcp_loaded = True
        if loader is None:
            from .mcp import load_mcp_tools
            loader = load_mcp_tools
        try:
            tools = loader()
        except Exception as e:  # MCP is optional; never break the agent
            print(f"[MCP] Warning: {e}", file=sys.stderr)
            return
        for tool in tools:
            self.register_mcp(tool)

    # -- lookup -----------------------------------------------------------

    def get(self, name: str) -> Tool | None:
        """Look up a tool (built-in or MCP) by registry name."""
        return self._tools.get(name)

    def builtins(self) -> list[Tool]:
        """Built-in tools in registration order."""
        return [self._tools[name] for name in self._builtin_names]

    def mcp_tools(self) -> list[Tool]:
        """MCP tools in registration order."""
        return [self._tools[name] for name in self._mcp_names]

    def all_tools(self) -> list[Tool]:
        """Built-ins first, then MCP tools; registration order preserved."""
        return self.builtins() + self.mcp_tools()
