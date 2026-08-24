"""Base class for all tools."""

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from .context import ToolContext


class ConcurrencyMode(str, Enum):
    """How a tool may be scheduled alongside other tool calls."""

    READ_ONLY = "read_only"
    RESOURCE_WRITE = "resource_write"
    EXCLUSIVE = "exclusive"


@dataclass(frozen=True)
class ResourceRef:
    """A normalized resource touched by a tool call."""

    namespace: str
    identifier: str
    recursive: bool = False

    def overlaps(self, other: "ResourceRef") -> bool:
        if self.namespace != other.namespace:
            return False
        if self.identifier == other.identifier:
            return True
        if self.namespace != "filesystem":
            return False

        left = Path(self.identifier)
        right = Path(other.identifier)
        return (
            self.recursive and right.is_relative_to(left)
        ) or (
            other.recursive and left.is_relative_to(right)
        )


def filesystem_resource(path: str, recursive: bool = False) -> ResourceRef:
    normalized = str(Path(path).expanduser().resolve())
    return ResourceRef("filesystem", normalized, recursive)


class Tool(ABC):
    """Minimal tool interface. Subclass this to add new capabilities."""

    name: str
    description: str
    parameters: dict  # JSON Schema for the function args
    # New and third-party tools are exclusive unless they explicitly opt in.
    concurrency_mode = ConcurrencyMode.EXCLUSIVE

    def __init__(self, context: ToolContext | None = None):
        self.context = context or ToolContext.default()

    def with_context(self, context: ToolContext) -> "Tool":
        """Return a shallow tool clone bound to one agent's state."""
        bound = copy.copy(self)
        bound.context = context
        return bound

    def resolve_path(self, path: str | Path) -> Path:
        return self.context.resolve_path(path)

    def concurrency_mode_for(self, arguments: dict) -> ConcurrencyMode:
        """Return scheduling policy for one call; tools may override dynamically."""
        return self.concurrency_mode

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Run the tool and return a text result."""
        ...

    def resources_read(self, arguments: dict) -> set[ResourceRef]:
        return set()

    def resources_written(self, arguments: dict) -> set[ResourceRef]:
        return set()

    def schema(self) -> dict:
        """OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
