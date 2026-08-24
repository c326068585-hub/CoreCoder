"""Per-agent filesystem and session state for built-in tools."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ToolContext:
    """Workspace state that must not leak between agents."""

    workspace_root: Path
    cwd: Path | None = None
    changed_files: set[str] = field(default_factory=set)
    restrict_to_workspace: bool = False

    def __post_init__(self):
        self.workspace_root = Path(self.workspace_root).expanduser().resolve()
        self.cwd = Path(self.cwd or self.workspace_root).expanduser().resolve()
        self._ensure_allowed(self.cwd)

    @classmethod
    def default(cls) -> "ToolContext":
        root = Path.cwd().resolve()
        return cls(workspace_root=root, cwd=root)

    def resolve_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        resolved = candidate.resolve()
        self._ensure_allowed(resolved)
        return resolved

    def set_cwd(self, path: str | Path):
        resolved = self.resolve_path(path)
        if not resolved.is_dir():
            raise ValueError(f"not a directory: {path}")
        self.cwd = resolved

    def child(self, *, share_changes: bool = False) -> "ToolContext":
        return ToolContext(
            workspace_root=self.workspace_root,
            cwd=self.cwd,
            changed_files=self.changed_files if share_changes else set(),
            restrict_to_workspace=self.restrict_to_workspace,
        )

    def _ensure_allowed(self, path: Path):
        if self.restrict_to_workspace and not path.is_relative_to(self.workspace_root):
            raise ValueError(f"path escapes workspace: {path}")
