"""Agent-local working set of active MCP tools (progressive disclosure).

The working set decides which MCP tools are exposed to the model this round.
It is per-Agent state: sub-agents own an independent working set and never
share mutable state with the parent.

Retention rules (once a tool is in the set it stays until eviction):
  - tools activated by ``search_tools`` or initial retrieval are added;
  - tools actually called successfully are marked ``used``;
  - a used tool is never evicted while the set is over budget unless every
    tool is used (then least-recently-activated goes first).

Eviction is applied at round boundaries (when active tools are rebuilt for
the next LLM call), never mid-round, so a tool the model already decided to
call in the current round can never vanish before it executes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import Tool


class MCPWorkingSet:
    """Bounded, agent-local collection of active MCP tools."""

    def __init__(self, max_size: int = 12) -> None:
        self.max_size = max(1, int(max_size))
        self._tools: dict[str, Tool] = {}  # insertion ordered
        self._used: set[str] = set()
        self._activation_order: dict[str, int] = {}  # monotonic recency
        self._counter = 0

    # -- queries ---------------------------------------------------------

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def contains(self, name: str) -> bool:
        return name in self._tools

    def active_tools(self) -> list["Tool"]:
        """Apply deterministic eviction (if over budget) and return tools."""
        self._enforce_bound()
        return list(self._tools.values())

    # -- mutation ---------------------------------------------------------

    def add(self, tool: "Tool") -> bool:
        """Add a tool; returns True when newly added (for telemetry).

        Re-adding an evicted tool gets a fresh (higher) recency stamp, so a
        just-reactivated tool is never treated as the oldest.
        """
        if tool.name in self._tools:
            return False
        self._tools[tool.name] = tool
        self._counter += 1
        self._activation_order[tool.name] = self._counter
        return True

    def mark_used(self, name: str) -> None:
        self._used.add(name)

    # -- eviction ----------------------------------------------------------

    def _enforce_bound(self) -> None:
        """Trim to ``max_size`` with deterministic priority:

        1. tools that were actually used are kept first;
        2. among the rest, the least-recently-activated tool is evicted.
        Only runs at round boundaries (caller guarantees no in-flight
        decisions reference the evicted tool).
        """
        while len(self._tools) > self.max_size:
            candidates = [name for name in self._tools if name not in self._used]
            if not candidates:
                candidates = list(self._tools)
            victim = min(
                candidates,
                key=lambda name: self._activation_order.get(name, 0),
            )
            del self._tools[victim]
