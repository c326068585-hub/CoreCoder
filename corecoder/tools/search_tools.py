"""Internal ``search_tools`` capability for progressive disclosure.

Only present in progressive mode. It searches the hidden MCP registry and
returns canonical names + short descriptions (never full schemas). Activation
(the tools actually becoming available next round) is performed by the Agent
after the call returns, so the tool itself has no side effects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import ConcurrencyMode, Tool

if TYPE_CHECKING:
    from .search import ToolSearchIndex
    from .working_set import MCPWorkingSet


class SearchToolsTool(Tool):
    """Discover MCP tools that are not currently in the active set."""

    name = "search_tools"
    concurrency_mode = ConcurrencyMode.READ_ONLY
    description = (
        "Search the MCP tool registry for external capabilities that are not "
        "currently available. Matching tools are activated and become "
        "callable from the next round."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Describe the capability you need, e.g. 'deployment failure diagnostics'",
            },
            "limit": {
                "type": "integer",
                "description": "Max results to activate (default 5)",
            },
        },
        "required": ["query"],
    }

    def __init__(self) -> None:
        self._index: "ToolSearchIndex | None" = None
        self._working_set: "MCPWorkingSet | None" = None
        # Last search hits, so the Agent can activate them + record telemetry.
        self.last_results: list[Tool] = []

    def bind(self, index: "ToolSearchIndex", working_set: "MCPWorkingSet") -> None:
        self._index = index
        self._working_set = working_set

    def execute(self, query: str = "", limit: int = 5) -> str:
        if not self._index:
            return "Error: search_tools not initialized (no MCP registry)"
        limit = max(1, min(int(limit or 5), 20))
        hits = self._index.search(query, top_k=limit)
        self.last_results = hits
        if not hits:
            return "No matching MCP tools found."
        lines = [f"- {tool.name}: {tool.description}" for tool in hits]
        return "Available MCP tools:\n" + "\n".join(lines)
