"""Disposable workspaces and reviewable patches for write sub-agents."""

import difflib
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path


_IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules",
    "__pycache__", ".pytest_cache", ".mypy_cache", "dist", "build",
}
_MAX_TEXT_BYTES = 1_000_000
_MAX_PATCH_CHARS = 40_000


@dataclass(frozen=True)
class FileChange:
    relative_path: str
    before: bytes | None
    after: bytes | None


@dataclass(frozen=True)
class WorkspaceChangeSet:
    changes: tuple[FileChange, ...]

    def apply(self, target_root: Path) -> tuple[bool, str]:
        """Apply atomically, three-way merging non-overlapping text changes."""
        target_root = target_root.resolve()
        conflicts = []
        planned: list[tuple[Path, bytes | None]] = []
        merged_files = 0
        for change in self.changes:
            target = (target_root / change.relative_path).resolve()
            if not target.is_relative_to(target_root):
                conflicts.append(f"unsafe path: {change.relative_path}")
                continue
            current = target.read_bytes() if target.is_file() else None
            if current == change.before:
                planned.append((target, change.after))
                continue
            if current == change.after:
                planned.append((target, current))
                continue
            merged = _three_way_merge(change.before, current, change.after)
            if merged is None:
                conflicts.append(change.relative_path)
            else:
                planned.append((target, merged))
                merged_files += 1
        if conflicts:
            return False, "Patch conflict in: " + ", ".join(conflicts)

        for target, content in planned:
            if content is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        suffix = f", three-way merged {merged_files}" if merged_files else ""
        return True, f"Applied {len(self.changes)} file change(s){suffix}"


class IsolatedWorkspace:
    """A temporary copy whose changes can be returned without touching source."""

    def __init__(self, source: Path):
        self.source = source.resolve()
        self._temp = None
        self.root: Path | None = None
        self._before: dict[str, bytes] = {}

    def __enter__(self) -> "IsolatedWorkspace":
        self._temp = tempfile.TemporaryDirectory(prefix="corecoder-agent-")
        self.root = Path(self._temp.name) / "workspace"
        shutil.copytree(
            self.source,
            self.root,
            ignore=shutil.ignore_patterns(*_IGNORED_DIRS),
        )
        self._before = self._snapshot(self.root)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._temp is not None:
            self._temp.cleanup()

    def patch(self) -> str:
        after = self._snapshot(self.root)
        chunks = []
        for relative in sorted(self._before.keys() | after.keys()):
            old = self._before.get(relative)
            new = after.get(relative)
            if old == new:
                continue
            if not self._is_text(old) or not self._is_text(new):
                action = "created" if old is None else "deleted" if new is None else "modified"
                chunks.append(f"Binary file {relative} {action}\n")
                continue
            old_text = old.decode("utf-8", errors="replace") if old is not None else ""
            new_text = new.decode("utf-8", errors="replace") if new is not None else ""
            chunks.extend(difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
                n=3,
            ))
        result = "".join(chunks)
        if not result:
            return "(no workspace changes)"
        if len(result) > _MAX_PATCH_CHARS:
            return result[:_MAX_PATCH_CHARS] + "\n... (patch truncated)\n"
        return result

    def changeset(self) -> WorkspaceChangeSet:
        after = self._snapshot(self.root)
        changes = tuple(
            FileChange(relative, self._before.get(relative), after.get(relative))
            for relative in sorted(self._before.keys() | after.keys())
            if self._before.get(relative) != after.get(relative)
        )
        return WorkspaceChangeSet(changes)

    @staticmethod
    def _snapshot(root: Path) -> dict[str, bytes]:
        result = {}
        for path in root.rglob("*"):
            if path.is_file():
                result[path.relative_to(root).as_posix()] = path.read_bytes()
        return result

    @staticmethod
    def _is_text(content: bytes | None) -> bool:
        if content is None:
            return True
        return len(content) <= _MAX_TEXT_BYTES and b"\x00" not in content


def _three_way_merge(
    base: bytes | None,
    current: bytes | None,
    incoming: bytes | None,
) -> bytes | None:
    """Merge independent line hunks; return None for ambiguous conflicts."""
    if base is None or current is None or incoming is None:
        return None
    if any(len(value) > _MAX_TEXT_BYTES or b"\x00" in value for value in (base, current, incoming)):
        return None
    try:
        base_lines = base.decode("utf-8").splitlines(keepends=True)
        current_lines = current.decode("utf-8").splitlines(keepends=True)
        incoming_lines = incoming.decode("utf-8").splitlines(keepends=True)
    except UnicodeDecodeError:
        return None

    current_hunks = _line_hunks(base_lines, current_lines, "current")
    incoming_hunks = _line_hunks(base_lines, incoming_lines, "incoming")
    for left in current_hunks:
        for right in incoming_hunks:
            if _hunks_conflict(left, right):
                return None

    merged = list(base_lines)
    # Apply from the end so base indexes remain valid. At an equal start,
    # replacements run before insertions, placing boundary insertions correctly.
    hunks = current_hunks + incoming_hunks
    hunks.sort(key=lambda h: (h[0], h[1] > h[0]), reverse=True)
    for start, end, replacement, _source in hunks:
        merged[start:end] = replacement
    return "".join(merged).encode("utf-8")


def _line_hunks(base: list[str], changed: list[str], source: str):
    matcher = difflib.SequenceMatcher(a=base, b=changed, autojunk=False)
    return [
        (i1, i2, changed[j1:j2], source)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    ]


def _hunks_conflict(left, right) -> bool:
    l_start, l_end, l_lines, _ = left
    r_start, r_end, r_lines, _ = right
    l_insert = l_start == l_end
    r_insert = r_start == r_end
    if l_insert and r_insert:
        return l_start == r_start and l_lines != r_lines
    if l_insert:
        return r_start < l_start < r_end
    if r_insert:
        return l_start < r_start < l_end
    return max(l_start, r_start) < min(l_end, r_end)
